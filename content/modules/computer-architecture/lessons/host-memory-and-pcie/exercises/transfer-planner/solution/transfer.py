"""Plan copies between host memory and a GPU: link rate, a fitted cost model, staging, packing, prefetching.

Times are in seconds, sizes in bytes, rates in byte/s. Nothing here measures or sleeps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

GIGATRANSFERS_PER_S = {3: 8e9, 4: 16e9, 5: 32e9}  # one bit per transfer and lane
ENCODING = 128 / 130  # generations 3 to 5 send 130 bits for every 128 bits of data
LANE_COUNTS = (1, 2, 4, 8, 16)
BITS_PER_BYTE = 8


@dataclass(frozen=True)
class Link:
    """Copying m > 0 bytes takes alpha_s + m / bytes_per_s."""

    alpha_s: float
    bytes_per_s: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.alpha_s) and self.alpha_s >= 0):
            raise ValueError("alpha_s must be finite and at least 0")
        if not (math.isfinite(self.bytes_per_s) and self.bytes_per_s > 0):
            raise ValueError("bytes_per_s must be finite and above 0")


@dataclass(frozen=True)
class Batch:
    """Tensors that travel in one copy: tensors[i] (an index into the input) starts at offsets[i]."""

    tensors: tuple[int, ...]
    offsets: tuple[int, ...]
    n_bytes: int


@dataclass(frozen=True)
class StepTimes:
    """When the copy of one step and the computation that needs it start and end."""

    copy_start: float
    copy_end: float
    compute_start: float
    compute_end: float


def link_rate(generation: int, lanes: int) -> float:
    """Line rate of a PCIe link in one direction, after the 128b/130b encoding, before packet headers.

    Raises ValueError for a generation other than 3, 4, 5 or a lane count that is not in LANE_COUNTS.
    """
    if generation not in GIGATRANSFERS_PER_S:
        raise ValueError(f"unknown generation {generation}")
    if lanes not in LANE_COUNTS:
        raise ValueError(f"a link cannot have {lanes} lanes")
    return GIGATRANSFERS_PER_S[generation] * lanes * ENCODING / BITS_PER_BYTE


def payload_rate(line_rate: float, payload_bytes: int, header_bytes: int) -> float:
    """Data rate left when every packet carries payload_bytes of data and header_bytes of everything else.

    Raises ValueError unless line_rate > 0, payload_bytes >= 1 and header_bytes >= 0.
    """
    if not line_rate > 0 or payload_bytes < 1 or header_bytes < 0:
        raise ValueError("need line_rate > 0, payload_bytes >= 1 and header_bytes >= 0")
    return line_rate * payload_bytes / (payload_bytes + header_bytes)


def copy_time(n_bytes: int, link: Link) -> float:
    """Time of one copy. Zero bytes need no copy and take 0. Raises ValueError if n_bytes < 0."""
    if n_bytes < 0:
        raise ValueError("n_bytes must be at least 0")
    return link.alpha_s + n_bytes / link.bytes_per_s if n_bytes else 0.0


def fit_link(sizes: Sequence[int], seconds: Sequence[float]) -> Link:
    """The Link that minimises the sum of ((predicted - measured) / measured)**2 with alpha_s >= 0.

    If the unconstrained minimum has a negative alpha_s, the answer is the minimum with alpha_s = 0.
    Raises ValueError if the lengths differ, a value is not finite and above 0, there are fewer than two
    different sizes, or the times do not grow with size (the best slope is not above 0). All times equal is such a
    case: test it directly, because rounding can turn that slope of 0 into a tiny positive number.
    """
    m = np.array(sizes, dtype=np.float64)
    t = np.array(seconds, dtype=np.float64)
    if m.ndim != 1 or m.shape != t.shape:
        raise ValueError("sizes and seconds must be sequences of the same length")
    if not (np.isfinite(m).all() and np.isfinite(t).all() and (m > 0).all() and (t > 0).all()):
        raise ValueError("sizes and seconds must be finite and above 0")
    if len(np.unique(m)) < 2:
        raise ValueError("need at least two different sizes")
    if (t == t[0]).all():  # rounding could turn this slope of 0 into a tiny positive one
        raise ValueError("the times do not grow with size")
    scale = m.max()  # keeps both columns near 1, so that least squares stays well conditioned
    rows = np.stack([1 / t, m / scale / t], axis=1)
    alpha, slope = (float(value) for value in np.linalg.lstsq(rows, np.ones(len(t)), rcond=None)[0])
    if slope <= 0:
        raise ValueError("the times do not grow with size")
    if alpha < 0:
        alpha, slope = 0.0, float(rows[:, 1].sum() / np.square(rows[:, 1]).sum())
    return Link(alpha, float(scale) / slope)


def staged_copy_time(n_bytes: int, chunk_bytes: int, buffers: int, memcpy_bytes_per_s: float, link: Link) -> float:
    """Time to copy pageable memory through a ring of pinned buffers of chunk_bytes each.

    Chunk i (the last one may be shorter) uses buffer i % buffers. The CPU fills one buffer at a time, in order, at
    memcpy_bytes_per_s, and may fill a buffer only after the link has sent what it held before. The link sends one
    chunk at a time, in order, after it has been filled; each send takes copy_time(chunk, link). The clock starts
    with the first fill and stops when the last send ends.

    Raises ValueError if n_bytes < 0, chunk_bytes < 1, buffers < 1 or memcpy_bytes_per_s <= 0.
    """
    if n_bytes < 0 or chunk_bytes < 1 or buffers < 1 or not memcpy_bytes_per_s > 0:
        raise ValueError("need n_bytes >= 0, chunk_bytes >= 1, buffers >= 1 and memcpy_bytes_per_s > 0")
    buffer_free = [0.0] * buffers
    fill_end = send_end = 0.0
    for i, start in enumerate(range(0, n_bytes, chunk_bytes)):
        size = min(chunk_bytes, n_bytes - start)
        fill_end = max(fill_end, buffer_free[i % buffers]) + size / memcpy_bytes_per_s
        send_end = max(send_end, fill_end) + copy_time(size, link)
        buffer_free[i % buffers] = send_end
    return send_end


def pack_tensors(sizes: Sequence[int], alignment: int, capacity: int) -> list[Batch]:
    """Lay tensors out in as few copies as an in-order pass gives, each of at most capacity bytes.

    Tensors keep their order. Each starts at the first multiple of alignment after the end of the tensor before it,
    and a new batch, starting at offset 0, is opened only when a tensor would end beyond capacity. n_bytes of a batch
    is where its last tensor ends: no padding is added there.

    Raises ValueError if alignment < 1, a size is below 1, or a tensor is larger than capacity.
    """
    if alignment < 1:
        raise ValueError("alignment must be at least 1")
    if any(size < 1 or size > capacity for size in sizes):
        raise ValueError("every size must be between 1 and capacity")
    batches: list[Batch] = []
    first = end = 0
    offsets: list[int] = []
    for i, size in enumerate(sizes):
        offset = -(-end // alignment) * alignment
        if offset + size > capacity:
            batches.append(Batch(tuple(range(first, i)), tuple(offsets), end))
            first, offsets, offset = i, [], 0
        offsets.append(offset)
        end = offset + size
    if offsets:
        batches.append(Batch(tuple(range(first, len(sizes))), tuple(offsets), end))
    return batches


def prefetch_timeline(copy_s: Sequence[float], compute_s: Sequence[float], buffers: int) -> list[StepTimes]:
    """Schedule steps that each need their own data on the GPU, with room there for the data of `buffers` steps.

    Everything starts as early as possible, from time 0. Copies run one at a time and in order, computations too, and
    a copy may run beside a computation. Computation i waits for copy i. Copy i also waits until computation
    i - buffers has ended, because it reuses that step's memory; buffers = 1 therefore never overlaps anything.

    Raises ValueError if the lengths differ, a time is negative or not finite, or buffers < 1.
    """
    if len(copy_s) != len(compute_s):
        raise ValueError("copy_s and compute_s must have the same length")
    if any(not (math.isfinite(t) and t >= 0) for t in (*copy_s, *compute_s)):
        raise ValueError("times must be finite and at least 0")
    if buffers < 1:
        raise ValueError("buffers must be at least 1")
    steps: list[StepTimes] = []
    for i, (copy, compute) in enumerate(zip(copy_s, compute_s, strict=True)):
        link_free = steps[-1].copy_end if steps else 0.0
        gpu_free = steps[-1].compute_end if steps else 0.0
        memory_free = steps[i - buffers].compute_end if i >= buffers else 0.0
        copy_start = max(link_free, memory_free)
        copy_end = copy_start + copy
        compute_start = max(copy_end, gpu_free)
        steps.append(StepTimes(copy_start, copy_end, compute_start, compute_start + compute))
    return steps


def gpu_idle(steps: Sequence[StepTimes]) -> float:
    """Time without computation between time 0 and the end of the last step; 0 for no steps."""
    if not steps:
        return 0.0
    return steps[-1].compute_end - sum(step.compute_end - step.compute_start for step in steps)


def main() -> None:
    line = link_rate(4, 8)
    print(f"PCIe 4.0 x8: {line / 1e9:.2f} GB/s line rate, {payload_rate(line, 256, 20) / 1e9:.2f} GB/s of data at most")

    # pinned host-to-GPU copies measured on an RTX 5060 Ti (the table in the lesson)
    sizes = [4 * 2**10, 64 * 2**10, 2**20, 16 * 2**20, 2**30]
    link = fit_link(sizes, [39.8e-6, 50.0e-6, 124.5e-6, 1340.3e-6, 79402.5e-6])
    print(f"fitted: alpha = {link.alpha_s * 1e6:.0f} us, {link.bytes_per_s / 1e9:.1f} GB/s")

    small = [4096] * 256
    packed = pack_tensors(small, 64, 2**20)
    separate_s = sum(copy_time(size, link) for size in small)
    packed_s = sum(copy_time(batch.n_bytes, link) for batch in packed)
    print(f"256 tensors of 4 KiB: {separate_s * 1e3:.2f} ms one by one, {packed_s * 1e3:.2f} ms in {len(packed)} copy")

    for buffers in (1, 2):
        steps = prefetch_timeline([10.0] * 8, [15.0] * 8, buffers)
        print(f"{buffers} buffer(s): 8 steps end at {steps[-1].compute_end:.0f}, GPU idle for {gpu_idle(steps):.0f}")


if __name__ == "__main__":
    main()
