"""Read a trace recorded by PyTorch Profiler: when was the GPU idle, what filled it, and who kept it waiting?"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Trace = Mapping[str, Any]
Interval = tuple[float, float]  # start and end in microseconds, start <= end

GPU_CATEGORIES = frozenset({"kernel", "gpu_memcpy", "gpu_memset"})
LAUNCH_CATEGORIES = frozenset({"cuda_runtime", "cuda_driver"})
UNLABELLED = "unlabelled"


@dataclass(frozen=True)
class GpuEvent:
    """One piece of work on the GPU. `correlation` is the number it shares with the CPU call that launched it."""

    name: str
    category: str
    stream: int
    correlation: int
    start_us: float
    end_us: float


@dataclass(frozen=True)
class IdleReport:
    """busy_us + idle_us is the length of the window; gaps are the idle intervals in order of time."""

    busy_us: float
    idle_us: float
    gaps: tuple[Interval, ...]


@dataclass(frozen=True)
class KernelTotal:
    """All runs of one kernel; share is its part of the time summed over all kernels."""

    name: str
    count: int
    total_us: float
    share: float


def _complete_events(trace: Trace) -> list[Mapping[str, Any]]:
    """Events that carry a duration ("ph" is "X"); flows, metadata and instants have none."""
    return [event for event in trace["traceEvents"] if event.get("ph") == "X"]


def gpu_events(trace: Trace) -> list[GpuEvent]:
    """Kernels, copies and memsets that ran on the GPU, ordered by (start_us, end_us, name)."""
    raise NotImplementedError


def merge_intervals(intervals: Sequence[Interval]) -> list[Interval]:
    """The union of the intervals as disjoint intervals in order; those that overlap or touch become one.

    Intervals of length 0 cover nothing and are dropped. Raises ValueError when an interval ends before it starts.
    """
    raise NotImplementedError


def idle_report(events: Sequence[GpuEvent], window: Interval) -> IdleReport:
    """Busy and idle time inside the window. Work on any stream makes the GPU busy; work outside does not count.

    Raises ValueError when the window has no positive length.
    """
    raise NotImplementedError


def top_kernels(events: Sequence[GpuEvent], k: int) -> list[KernelTotal]:
    """The k kernels with the largest total time, largest first; equal totals are ordered by name.

    Copies and memsets are not kernels. Raises ValueError when k is below 1.
    """
    raise NotImplementedError


def annotated_ranges(trace: Trace) -> dict[str, list[Interval]]:
    """The CPU ranges opened with record_function (category "user_annotation"): label -> intervals in order."""
    raise NotImplementedError


def _overlap(left: Sequence[Interval], right: Sequence[Interval]) -> float:
    """Total length of the intersection of two unions of intervals."""
    disjoint_right = merge_intervals(right)
    return sum(
        max(0.0, min(end, other_end) - max(start, other_start))
        for start, end in merge_intervals(left)
        for other_start, other_end in disjoint_right
    )


def attribute_idle(gaps: Sequence[Interval], ranges: Mapping[str, Sequence[Interval]]) -> dict[str, float]:
    """Idle time during which the CPU was inside each labelled range, plus UNLABELLED for the rest.

    Ranges that overlap each other each get the time they cover, so nested labels can add up to more than the idle
    time; UNLABELLED counts only time covered by no range. Raises ValueError when a label is UNLABELLED itself.
    """
    raise NotImplementedError


def queue_delays(trace: Trace) -> list[float]:
    """For each kernel, in the order of gpu_events, the time from the end of its launch call to its start.

    A kernel may start before the call returns; its delay is then 0. A kernel without a launch call in the trace
    (launched before recording began) is left out.
    """
    raise NotImplementedError


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("decode_trace.json")
    trace = json.loads(path.read_text(encoding="utf-8"))
    events = gpu_events(trace)
    ranges = annotated_ranges(trace)
    starts, ends = zip(*(interval for intervals in ranges.values() for interval in intervals), strict=True)
    window = (min(starts), max(ends))
    report = idle_report(events, window)
    length = window[1] - window[0]
    print(f"{len(events)} GPU events in {length / 1e3:.1f} ms: busy {report.busy_us / length:.1%}")
    for label, idle_us in attribute_idle(report.gaps, ranges).items():
        print(f"  idle during {label:12s} {idle_us / 1e3:7.2f} ms")
    for kernel in top_kernels(events, 4):
        print(f"  {kernel.share:6.1%} {kernel.count:4d} x {kernel.name}")
    delays = sorted(queue_delays(trace))
    if delays:
        print(f"  median time a kernel waits in the queue: {delays[len(delays) // 2]:.0f} us")


if __name__ == "__main__":
    main()
