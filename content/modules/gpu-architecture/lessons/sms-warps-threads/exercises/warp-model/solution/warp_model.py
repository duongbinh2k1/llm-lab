"""How an SM spends its cycles: warps, divergence, occupancy and one warp scheduler."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

WARP_SIZE = 32

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class WarpCost:
    """Issue cycles summed over warps, the lane-cycles they offered, and the lane-cycles that did work."""

    cycles: int
    lane_cycles: int
    useful: int

    @property
    def efficiency(self) -> float:
        """Share of the offered lane-cycles that did work; 1.0 when nothing was issued."""
        return self.useful / self.lane_cycles if self.lane_cycles else 1.0


@dataclass(frozen=True)
class Kernel:
    """What one thread block asks for."""

    threads_per_block: int
    registers_per_thread: int
    shared_bytes_per_block: int = 0

    def __post_init__(self) -> None:
        if self.threads_per_block < 1 or self.registers_per_thread < 1 or self.shared_bytes_per_block < 0:
            raise ValueError("a block needs at least one thread and one register, and no negative shared memory")


@dataclass(frozen=True)
class Sm:
    """What one streaming multiprocessor offers.

    `registers` are split evenly between `schedulers`; a warp takes all of its registers, in steps of `register_unit`,
    from one of these parts.
    """

    max_warps: int
    max_blocks: int
    registers: int = 65_536
    shared_bytes: int = 0
    register_unit: int = 256
    schedulers: int = 4


@dataclass(frozen=True)
class Occupancy:
    """Blocks and warps resident on one SM at once, and every limit that stops one more block."""

    blocks: int
    warps: int
    limiters: tuple[str, ...]


@dataclass(frozen=True)
class Schedule:
    """`cycles` until the last result is ready; `issued` counts the cycles that issued an instruction."""

    cycles: int
    issued: int

    @property
    def utilization(self) -> float:
        return self.issued / self.cycles


def _split_into_warps(values: npt.ArrayLike, warp_size: int) -> list[IntArray]:
    """Consecutive groups of `warp_size` values; the last group may be shorter."""
    array = np.array(values, dtype=np.int64)
    if array.ndim != 1 or warp_size < 1:
        raise ValueError("need one value per thread and a positive warp size")
    return [array[start : start + warp_size] for start in range(0, array.size, warp_size)]


def branch_cost(path_of_thread: npt.ArrayLike, path_cycles: Sequence[int], warp_size: int = WARP_SIZE) -> WarpCost:
    """Cost of a branch: a warp runs, one after another, every path that at least one of its threads takes."""
    if any(cycles < 0 for cycles in path_cycles):
        raise ValueError("path_cycles must not be negative")
    cost_of = np.array(path_cycles, dtype=np.int64)
    warps = _split_into_warps(path_of_thread, warp_size)
    if any(warp.min() < 0 or warp.max() >= cost_of.size for warp in warps):
        raise ValueError("a thread takes a path that has no cost")
    cycles = sum(int(cost_of[np.unique(warp)].sum()) for warp in warps)
    useful = sum(int(cost_of[warp].sum()) for warp in warps)
    return WarpCost(cycles, cycles * warp_size, useful)


def loop_cost(trip_counts: npt.ArrayLike, body_cycles: int, warp_size: int = WARP_SIZE) -> WarpCost:
    """Cost of a loop whose trip count differs per thread: a warp goes on until its last thread leaves."""
    warps = _split_into_warps(trip_counts, warp_size)
    if body_cycles < 0 or any(warp.min() < 0 for warp in warps):
        raise ValueError("body_cycles and trip counts must not be negative")
    cycles = sum(int(warp.max()) for warp in warps) * body_cycles
    useful = sum(int(warp.sum()) for warp in warps) * body_cycles
    return WarpCost(cycles, cycles * warp_size, useful)


def occupancy(kernel: Kernel, sm: Sm) -> Occupancy:
    """How many blocks of `kernel` can be resident on `sm`, with the names of all limits that are reached."""
    warps_per_block = math.ceil(kernel.threads_per_block / WARP_SIZE)
    registers_per_warp = math.ceil(kernel.registers_per_thread * WARP_SIZE / sm.register_unit) * sm.register_unit
    warps_with_registers = sm.registers // sm.schedulers // registers_per_warp * sm.schedulers
    limits = {
        "warps": sm.max_warps // warps_per_block,
        "blocks": sm.max_blocks,
        "registers": warps_with_registers // warps_per_block,
    }
    if kernel.shared_bytes_per_block > 0:
        limits["shared"] = sm.shared_bytes // kernel.shared_bytes_per_block
    blocks = min(limits.values())
    return Occupancy(
        blocks, blocks * warps_per_block, tuple(sorted(n for n, limit in limits.items() if limit == blocks))
    )


def warps_to_saturate(latency: int, issue_per_cycle: int = 1) -> int:
    """Warps that keep `issue_per_cycle` issue slots busy when each warp waits `latency` cycles per instruction."""
    if latency < 1 or issue_per_cycle < 1:
        raise ValueError("latency and issue_per_cycle must be positive")
    return latency * issue_per_cycle


def simulate_scheduler(num_warps: int, latencies: Sequence[int]) -> Schedule:
    """One scheduler, one issue per cycle; every warp runs the same chain of dependent instructions.

    Instruction i of a warp may issue once instruction i - 1 of that warp has finished, `latencies[i - 1]` cycles
    after its own issue. Among the warps that may issue, the one that issued longest ago goes first (a warp that
    never issued counts as longest ago); ties go to the lower index.
    """
    if num_warps < 1 or not latencies or min(latencies) < 1:
        raise ValueError("need a warp, an instruction, and latencies of at least one cycle")
    ready_at = [0] * num_warps
    last_issue = [-1] * num_warps
    done = [0] * num_warps
    cycle = finish = 0
    while min(done) < len(latencies):
        waiting = [w for w in range(num_warps) if done[w] < len(latencies)]
        ready = [w for w in waiting if ready_at[w] <= cycle]
        if not ready:
            cycle = min(ready_at[w] for w in waiting)
            continue
        warp = min(ready, key=lambda w: (last_issue[w], w))
        ready_at[warp] = cycle + latencies[done[warp]]
        finish = max(finish, ready_at[warp])
        last_issue[warp] = cycle
        done[warp] += 1
        cycle += 1
    return Schedule(finish, num_warps * len(latencies))


def main() -> None:
    """The two divergence patterns of the lesson, the occupancy of one kernel, and a scheduler filling up."""
    threads = np.arange(256)
    print("4 paths, neighbours differ:", branch_cost(threads % 4, [100] * 4))
    print("4 paths, warp by warp:     ", branch_cost(threads // 32 % 4, [100] * 4))
    h100 = Sm(max_warps=64, max_blocks=32, shared_bytes=228 * 1024)
    print("256 threads, 40 registers: ", occupancy(Kernel(256, 40, 16 * 1024), h100))
    for warps in (1, 2, 4, 8):
        print(warps, "warps, latency 4:", round(simulate_scheduler(warps, [4] * 1000).utilization, 3))


if __name__ == "__main__":
    main()
