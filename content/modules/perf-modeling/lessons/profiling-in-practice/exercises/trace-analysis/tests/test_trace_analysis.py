from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import pytest
import trace_analysis
from trace_analysis import (
    GpuEvent,
    IdleReport,
    KernelTotal,
    annotated_ranges,
    attribute_idle,
    gpu_events,
    idle_report,
    merge_intervals,
    queue_delays,
    top_kernels,
)


def gpu(name: str, ts: float, dur: float, *, cat: str = "kernel", stream: int = 7, corr: int = 0) -> dict[str, Any]:
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": {"stream": stream, "correlation": corr}}


def cpu(name: str, ts: float, dur: float, *, cat: str = "cuda_runtime", corr: int = 0) -> dict[str, Any]:
    args = {"correlation": corr} if cat.startswith("cuda") else {}
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "args": args}


def trace(*events: dict[str, Any]) -> dict[str, Any]:
    return {"schemaVersion": 1, "traceEvents": list(events)}


def event(start: float, end: float, name: str = "k", category: str = "kernel", stream: int = 7) -> GpuEvent:
    return GpuEvent(name, category, stream, 0, start, end)


def recorded() -> dict[str, Any]:
    path = Path(trace_analysis.__file__).with_name("decode_trace.json")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


# ---- gpu_events


def test_gpu_events_reads_every_field():
    assert gpu_events(trace(gpu("matmul", 10, 5, stream=9, corr=42))) == [GpuEvent("matmul", "kernel", 9, 42, 10, 15)]


def test_gpu_events_keeps_kernels_copies_and_memsets_only():
    found = gpu_events(
        trace(
            gpu("k", 0, 1),
            gpu("c", 2, 1, cat="gpu_memcpy"),
            gpu("s", 4, 1, cat="gpu_memset"),
            cpu("aten::mm", 0, 9, cat="cpu_op"),
            cpu("cudaLaunchKernel", 0, 1),
            cpu("forward", 0, 9, cat="user_annotation"),
        )
    )
    assert [(e.name, e.category) for e in found] == [("k", "kernel"), ("c", "gpu_memcpy"), ("s", "gpu_memset")]


def test_gpu_events_skips_events_without_a_duration():
    flow = {"ph": "s", "cat": "ac2g", "name": "ac2g", "ts": 1, "id": 5}
    meta = {"ph": "M", "name": "process_name", "args": {"name": "python"}}
    instant = {"ph": "i", "name": "Record Window End", "ts": 3}
    assert [e.name for e in gpu_events(trace(flow, meta, gpu("k", 0, 1), instant))] == ["k"]


def test_gpu_events_are_ordered_by_start_then_end_then_name():
    found = gpu_events(trace(gpu("b", 5, 1), gpu("z", 0, 9), gpu("a", 5, 1), gpu("c", 5, 0.5)))
    assert [e.name for e in found] == ["z", "c", "a", "b"]


def test_a_trace_without_gpu_work_gives_no_events():
    assert gpu_events(trace()) == []


# ---- merge_intervals


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        ([], []),
        ([(1, 3)], [(1, 3)]),
        ([(1, 3), (5, 6)], [(1, 3), (5, 6)]),
        ([(1, 3), (2, 6)], [(1, 6)]),
        ([(1, 3), (3, 6)], [(1, 6)]),
        ([(1, 9), (2, 3)], [(1, 9)]),
        ([(5, 6), (1, 3), (2, 4)], [(1, 4), (5, 6)]),
        ([(1, 9), (2, 3), (4, 10)], [(1, 10)]),
    ],
    ids=["none", "one", "apart", "overlap", "touch", "inside", "unsorted", "long-then-short"],
)
def test_merge_intervals(intervals, expected):
    assert merge_intervals(intervals) == expected


def test_an_interval_of_length_zero_covers_nothing():
    assert merge_intervals([(4, 4)]) == []
    assert merge_intervals([(1, 3), (4, 4), (5, 6)]) == [(1, 3), (5, 6)]


def test_merge_intervals_rejects_an_interval_that_ends_before_it_starts():
    with pytest.raises(ValueError):
        merge_intervals([(1, 3), (6, 5)])


def test_merge_intervals_does_not_reorder_its_input():
    intervals = [(5, 6), (1, 3)]
    merge_intervals(intervals)
    assert intervals == [(5, 6), (1, 3)]


# ---- idle_report


def test_idle_report_by_hand():
    report = idle_report([event(2, 4), event(6, 7)], (0, 10))
    assert report == IdleReport(busy_us=3, idle_us=7, gaps=((0, 2), (4, 6), (7, 10)))


def test_overlapping_streams_are_not_counted_twice():
    report = idle_report([event(0, 6, stream=7), event(4, 10, stream=13)], (0, 10))
    assert report == IdleReport(10, 0, ())


def test_copies_keep_the_gpu_busy_too():
    assert idle_report([event(0, 5, category="gpu_memcpy")], (0, 10)).busy_us == 5


def test_work_is_cut_at_the_window():
    report = idle_report([event(-5, 2), event(8, 20), event(30, 40), event(-9, -8)], (0, 10))
    assert report == IdleReport(4, 6, ((2, 8),))


def test_an_event_longer_than_the_window_fills_it():
    assert idle_report([event(-5, 50)], (0, 10)) == IdleReport(10, 0, ())


def test_without_events_the_whole_window_is_idle():
    assert idle_report([], (3, 10)) == IdleReport(0, 7, ((3, 10),))


@pytest.mark.parametrize("window", [(5, 5), (6, 5)])
def test_idle_report_rejects_an_empty_window(window):
    with pytest.raises(ValueError):
        idle_report([event(0, 1)], window)


def test_idle_report_agrees_with_counting_every_microsecond():
    rng = random.Random(5)
    for _ in range(200):
        spans = [(start := rng.randint(-10, 60), start + rng.randint(0, 12)) for _ in range(rng.randint(0, 12))]
        busy = sum(any(start <= t < end for start, end in spans) for t in range(0, 50))
        report = idle_report([event(start, end) for start, end in spans], (0, 50))
        assert (report.busy_us, report.idle_us) == (busy, 50 - busy)
        assert sum(end - start for start, end in report.gaps) == report.idle_us


# ---- top_kernels


KERNELS = [event(0, 3, "a"), event(3, 4, "b"), event(4, 7, "a"), event(7, 9, "c"), event(9, 99, "copy", "gpu_memcpy")]


def test_top_kernels_sums_the_runs_of_each_kernel():
    assert top_kernels(KERNELS, 2) == [KernelTotal("a", 2, 6, 6 / 9), KernelTotal("c", 1, 2, 2 / 9)]


def test_shares_are_of_all_kernels_not_of_the_ones_returned():
    assert sum(kernel.share for kernel in top_kernels(KERNELS, 10)) == pytest.approx(1)
    assert top_kernels(KERNELS, 1)[0].share == pytest.approx(6 / 9)


def test_equal_totals_are_ordered_by_name():
    events = [event(0, 2, "z"), event(2, 3, "m"), event(3, 4, "m"), event(4, 6, "b")]
    assert [kernel.name for kernel in top_kernels(events, 3)] == ["b", "m", "z"]


def test_top_kernels_without_kernels_is_empty():
    assert top_kernels([event(0, 5, "copy", "gpu_memcpy")], 3) == []


@pytest.mark.parametrize("k", [0, -1])
def test_top_kernels_rejects_k_below_one(k):
    with pytest.raises(ValueError):
        top_kernels(KERNELS, k)


# ---- annotated_ranges


def test_annotated_ranges_groups_by_label_in_order_of_time():
    note = {"cat": "user_annotation"}
    found = annotated_ranges(trace(cpu("step", 10, 2, **note), cpu("load", 5, 1, **note), cpu("step", 0, 3, **note)))
    assert found == {"step": [(0, 3), (10, 12)], "load": [(5, 6)]}


def test_ranges_with_one_label_stay_separate_when_they_touch():
    note = {"cat": "user_annotation"}
    found = annotated_ranges(trace(cpu("step", 0, 3, **note), cpu("step", 3, 2, **note)))
    assert found == {"step": [(0, 3), (3, 5)]}, "two steps, not one long step"


def test_annotated_ranges_ignores_the_copy_on_the_gpu_timeline():
    found = annotated_ranges(
        trace(cpu("step", 0, 3, cat="user_annotation"), cpu("step", 1, 9, cat="gpu_user_annotation"), gpu("k", 0, 1))
    )
    assert found == {"step": [(0, 3)]}


# ---- attribute_idle


def test_attribute_idle_by_hand():
    gaps = [(0, 4), (10, 20)]
    ranges = {"load": [(2, 12)], "sample": [(15, 18)]}
    assert attribute_idle(gaps, ranges) == {"load": 4, "sample": 3, "unlabelled": 7}


def test_a_range_split_in_parts_is_summed():
    assert attribute_idle([(0, 10)], {"s": [(1, 2), (4, 7), (20, 30)]}) == {"s": 4, "unlabelled": 6}


def test_ranges_with_one_label_that_overlap_count_once():
    assert attribute_idle([(0, 10)], {"s": [(1, 5), (3, 6)]}) == {"s": 5, "unlabelled": 5}


def test_nested_labels_each_get_their_time_and_leave_the_rest_unchanged():
    assert attribute_idle([(0, 10)], {"step": [(0, 8)], "sample": [(5, 7)]}) == {
        "step": 8,
        "sample": 2,
        "unlabelled": 2,
    }


def test_labels_without_overlap_are_reported_as_zero():
    assert attribute_idle([(0, 1)], {"load": [(5, 6)]}) == {"load": 0, "unlabelled": 1}
    assert attribute_idle([], {"load": [(5, 6)]}) == {"load": 0, "unlabelled": 0}


def test_unlabelled_is_reserved():
    with pytest.raises(ValueError):
        attribute_idle([(0, 1)], {"unlabelled": [(0, 1)]})


def test_attribute_idle_agrees_with_counting_every_microsecond():
    rng = random.Random(6)

    def spans(count: int) -> list[tuple[int, int]]:
        return [(start := rng.randint(0, 50), start + rng.randint(1, 9)) for _ in range(count)]

    def covers(intervals: list[tuple[int, int]], t: int) -> bool:
        return any(start <= t < end for start, end in intervals)

    for _ in range(100):
        gaps, a, b = merge_intervals(spans(5)), spans(3), spans(3)
        expected = {
            "a": sum(covers(gaps, t) and covers(a, t) for t in range(70)),
            "b": sum(covers(gaps, t) and covers(b, t) for t in range(70)),
            "unlabelled": sum(covers(gaps, t) and not covers(a + b, t) for t in range(70)),
        }
        assert attribute_idle(gaps, {"a": a, "b": b}) == expected


# ---- queue_delays


def test_queue_delays_match_kernels_to_launches_by_correlation():
    data = trace(
        cpu("cudaLaunchKernel", 0, 2, corr=1),
        cpu("cudaLaunchKernel", 3, 2, corr=2),
        gpu("second", 40, 5, corr=2),
        gpu("first", 10, 30, corr=1),
    )
    assert queue_delays(data) == [8, 35]


def test_queue_delays_follow_the_order_on_the_gpu_not_the_order_of_the_calls():
    data = trace(
        cpu("cudaLaunchKernel", 0, 2, corr=1),
        cpu("cudaLaunchKernel", 3, 2, corr=2),
        gpu("launched first", 40, 5, corr=1, stream=7),
        gpu("launched second", 10, 5, corr=2, stream=13),
    )
    assert queue_delays(data) == [5, 38]


def test_a_kernel_that_starts_before_the_call_returns_did_not_wait():
    assert queue_delays(trace(cpu("cudaLaunchKernel", 0, 9, corr=1), gpu("k", 4, 1, corr=1))) == [0]


def test_launches_through_the_driver_count_too():
    assert queue_delays(trace(cpu("cuLaunchKernel", 0, 2, cat="cuda_driver", corr=1), gpu("k", 5, 1, corr=1))) == [3]


def test_copies_and_kernels_without_a_launch_are_left_out():
    data = trace(
        cpu("cudaMemcpyAsync", 0, 1, corr=1),
        gpu("copy", 5, 1, cat="gpu_memcpy", corr=1),
        gpu("launched before recording", 6, 1, corr=99),
    )
    assert queue_delays(data) == []


# ---- the recorded trace


def test_the_recorded_trace_adds_up():
    data = recorded()
    events = gpu_events(data)
    ranges = annotated_ranges(data)
    bounds = [interval for intervals in ranges.values() for interval in intervals]
    window = (min(start for start, _ in bounds), max(end for _, end in bounds))
    report = idle_report(events, window)
    assert report.busy_us + report.idle_us == pytest.approx(window[1] - window[0])
    idle = attribute_idle(report.gaps, ranges)
    assert sum(idle.values()) == pytest.approx(report.idle_us, abs=1e-3), "the ranges in this trace do not overlap"
    assert max(idle, key=lambda label: idle[label]) == "sample"


def test_in_the_recorded_trace_equal_steps_differ_in_busy_time():
    data = recorded()
    events = gpu_events(data)
    first, second = annotated_ranges(data)["decode_step"]
    end = max(event.end_us for event in events)
    slow, fast = idle_report(events, (first[0], second[0])), idle_report(events, (second[0], end))
    assert slow.busy_us / fast.busy_us == pytest.approx(1.77, abs=0.01)


def test_in_the_recorded_trace_two_matmul_kernels_lead():
    top = top_kernels(gpu_events(recorded()), 2)
    assert all("cutlass" in kernel.name for kernel in top)
    assert sum(kernel.share for kernel in top) > 0.9


def test_nothing_changes_the_trace():
    data = trace(
        cpu("cudaLaunchKernel", 0, 1, corr=1),
        gpu("b", 9, 1, corr=1),
        gpu("a", 2, 1),
        cpu("s", 5, 9, cat="user_annotation"),
        cpu("s", 0, 2, cat="user_annotation"),
    )
    before = copy.deepcopy(data)
    gpu_events(data)
    annotated_ranges(data)
    queue_delays(data)
    assert data == before
