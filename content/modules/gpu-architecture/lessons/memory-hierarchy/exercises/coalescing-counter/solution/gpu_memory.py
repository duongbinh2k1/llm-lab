"""What an access really moves: 32-byte transactions per warp, layouts, an LRU cache, bandwidth from pins."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

WARP_SIZE = 32
SEGMENT_BYTES = 32
ACCESS_SIZES = (1, 2, 4, 8, 16)  # sizes a CUDA load can have

IntArray = npt.NDArray[np.int64]
Layout = Literal["aos", "soa"]


@dataclass(frozen=True)
class AccessReport:
    """Transactions of a whole access, the bytes they move, and the distinct bytes each warp asked for, summed."""

    transactions: int
    moved_bytes: int
    requested_bytes: int

    @property
    def efficiency(self) -> float:
        """Requested over moved bytes; 1.0 when nothing moved."""
        return self.requested_bytes / self.moved_bytes if self.moved_bytes else 1.0


def _checked_addresses(addresses: npt.ArrayLike, access_bytes: int, segment_bytes: int) -> IntArray:
    """A copy as int64. ValueError unless one address per thread, each a non-negative multiple of `access_bytes`."""
    array = np.array(addresses, dtype=np.int64)
    if access_bytes not in ACCESS_SIZES or segment_bytes < 1 or segment_bytes % access_bytes:
        raise ValueError("access_bytes must be 1, 2, 4, 8 or 16 and divide segment_bytes")
    if array.ndim != 1 or (array < 0).any() or (array % access_bytes).any():
        raise ValueError("addresses must be one non-negative multiple of access_bytes per thread")
    return array


def warp_transactions(
    addresses: npt.ArrayLike,
    access_bytes: int,
    active: npt.ArrayLike | None = None,
    segment_bytes: int = SEGMENT_BYTES,
) -> int:
    """Segments that one warp's load touches; threads whose `active` flag is False do not take part."""
    array = _checked_addresses(addresses, access_bytes, segment_bytes)
    if active is not None:
        mask = np.array(active, dtype=bool)
        if mask.shape != array.shape:
            raise ValueError("active needs one flag per thread")
        array = array[mask]
    return int(np.unique(array // segment_bytes).size)


def coalescing(
    addresses: npt.ArrayLike,
    access_bytes: int,
    warp_size: int = WARP_SIZE,
    segment_bytes: int = SEGMENT_BYTES,
) -> AccessReport:
    """Cost of one load by many threads: threads are grouped into warps in order, each warp coalesces alone."""
    array = _checked_addresses(addresses, access_bytes, segment_bytes)
    if warp_size < 1:
        raise ValueError("warp_size must be positive")
    warps = [array[start : start + warp_size] for start in range(0, array.size, warp_size)]
    transactions = sum(warp_transactions(warp, access_bytes, None, segment_bytes) for warp in warps)
    requested = sum(int(np.unique(warp).size) for warp in warps) * access_bytes
    return AccessReport(transactions, transactions * segment_bytes, requested)


def field_addresses(
    layout: Layout, num_records: int, num_fields: int, field: int, field_bytes: int, base: int = 0
) -> IntArray:
    """Byte address of one field of records 0, 1, ...: records side by side ("aos") or fields side by side ("soa")."""
    if num_records < 0 or not 0 <= field < num_fields or field_bytes < 1 or base < 0:
        raise ValueError("bad record count, field, field size or base")
    record = np.arange(num_records, dtype=np.int64)
    if layout == "aos":
        index = record * num_fields + field
    elif layout == "soa":
        index = field * num_records + record
    else:
        raise ValueError(f"unknown layout {layout!r}")
    return base + index * field_bytes


def lru_misses(line_ids: Iterable[int], capacity_lines: int) -> int:
    """Misses of a cache that holds `capacity_lines` lines, any line anywhere, and evicts the least recently used."""
    if capacity_lines < 1:
        raise ValueError("capacity_lines must be positive")
    cached: OrderedDict[int, None] = OrderedDict()
    misses = 0
    for line in line_ids:
        if line in cached:
            cached.move_to_end(line)
            continue
        misses += 1
        if len(cached) == capacity_lines:
            cached.popitem(last=False)
        cached[line] = None
    return misses


def memory_bandwidth(bus_bits: int, gbit_per_pin: float) -> float:
    """Peak bandwidth in byte/s of a bus of `bus_bits` data pins at `gbit_per_pin` Gbit/s each."""
    if bus_bits < 1 or gbit_per_pin <= 0:
        raise ValueError("bus width and pin speed must be positive")
    return bus_bits * gbit_per_pin * 1e9 / 8


def transactions_in_flight(bandwidth: float, latency_s: float, transaction_bytes: int = SEGMENT_BYTES) -> float:
    """Transactions that must be on their way at any moment to sustain `bandwidth` byte/s at `latency_s`."""
    if bandwidth <= 0 or latency_s <= 0 or transaction_bytes < 1:
        raise ValueError("bandwidth, latency and transaction size must be positive")
    return bandwidth * latency_s / transaction_bytes


def main() -> None:
    """The stride table, AoS against SoA, a cyclic scan just above the cache size, and two bandwidths."""
    for stride in (1, 2, 4, 8, 16):
        report = coalescing(np.arange(1024) * 4 * stride, 4)
        print(f"stride {stride:2d}: {report.transactions:5d} transactions, efficiency {report.efficiency:.3f}")
    layouts: tuple[Layout, Layout] = ("aos", "soa")
    for layout in layouts:
        print(layout, coalescing(field_addresses(layout, 1024, 8, 2, 4), 4))
    for lines in (100, 101):
        print(lines, "lines, 10 passes, room for 100:", lru_misses(list(range(lines)) * 10, 100), "misses")
    print("H100", memory_bandwidth(5120, 5.238) / 1e12, "TB/s; RTX 5060 Ti", memory_bandwidth(128, 28) / 1e9, "GB/s")


if __name__ == "__main__":
    main()
