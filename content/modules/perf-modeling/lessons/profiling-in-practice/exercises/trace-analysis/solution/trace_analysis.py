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
    found = [
        GpuEvent(
            name=event["name"],
            category=event["cat"],
            stream=event["args"]["stream"],
            correlation=event["args"]["correlation"],
            start_us=event["ts"],
            end_us=event["ts"] + event["dur"],
        )
        for event in _complete_events(trace)
        if event.get("cat") in GPU_CATEGORIES
    ]
    return sorted(found, key=lambda event: (event.start_us, event.end_us, event.name))


def merge_intervals(intervals: Sequence[Interval]) -> list[Interval]:
    """The union of the intervals as disjoint intervals in order; those that overlap or touch become one.

    Intervals of length 0 cover nothing and are dropped. Raises ValueError when an interval ends before it starts.
    """
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError(f"interval ends before it starts: ({start}, {end})")
        if end == start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def idle_report(events: Sequence[GpuEvent], window: Interval) -> IdleReport:
    """Busy and idle time inside the window. Work on any stream makes the GPU busy; work outside does not count.

    Raises ValueError when the window has no positive length.
    """
    window_start, window_end = window
    if window_end <= window_start:
        raise ValueError(f"the window must have a positive length, got {window}")
    clipped = [
        (max(event.start_us, window_start), min(event.end_us, window_end))
        for event in events
        if event.start_us < window_end and event.end_us > window_start
    ]
    gaps: list[Interval] = []
    free_from = window_start
    for start, end in merge_intervals(clipped):
        if start > free_from:
            gaps.append((free_from, start))
        free_from = end
    if free_from < window_end:
        gaps.append((free_from, window_end))
    idle_us = sum(end - start for start, end in gaps)
    return IdleReport(window_end - window_start - idle_us, idle_us, tuple(gaps))


def top_kernels(events: Sequence[GpuEvent], k: int) -> list[KernelTotal]:
    """The k kernels with the largest total time, largest first; equal totals are ordered by name.

    Copies and memsets are not kernels. Raises ValueError when k is below 1.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    durations: dict[str, list[float]] = {}
    for event in events:
        if event.category == "kernel":
            durations.setdefault(event.name, []).append(event.end_us - event.start_us)
    totals = {name: sum(values) for name, values in durations.items()}
    everything = sum(totals.values())
    ranked = sorted(totals, key=lambda name: (-totals[name], name))
    return [
        KernelTotal(name, len(durations[name]), totals[name], totals[name] / everything if everything else 0.0)
        for name in ranked[:k]
    ]


def annotated_ranges(trace: Trace) -> dict[str, list[Interval]]:
    """The CPU ranges opened with record_function (category "user_annotation"): label -> intervals in order."""
    ranges: dict[str, list[Interval]] = {}
    for event in _complete_events(trace):
        if event.get("cat") == "user_annotation":
            ranges.setdefault(event["name"], []).append((event["ts"], event["ts"] + event["dur"]))
    return {label: sorted(intervals) for label, intervals in ranges.items()}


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
    if UNLABELLED in ranges:
        raise ValueError(f"{UNLABELLED!r} is reserved for time outside every range")
    covered = [interval for intervals in ranges.values() for interval in intervals]
    idle_us = sum(end - start for start, end in merge_intervals(gaps))
    result = {label: _overlap(gaps, intervals) for label, intervals in ranges.items()}
    return {**result, UNLABELLED: idle_us - _overlap(gaps, covered)}


def queue_delays(trace: Trace) -> list[float]:
    """For each kernel, in the order of gpu_events, the time from the end of its launch call to its start.

    A kernel may start before the call returns; its delay is then 0. A kernel without a launch call in the trace
    (launched before recording began) is left out.
    """
    launch_end = {
        event["args"]["correlation"]: event["ts"] + event["dur"]
        for event in _complete_events(trace)
        if event.get("cat") in LAUNCH_CATEGORIES
    }
    return [
        max(0.0, event.start_us - launch_end[event.correlation])
        for event in gpu_events(trace)
        if event.category == "kernel" and event.correlation in launch_end
    ]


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
