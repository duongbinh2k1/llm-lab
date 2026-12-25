"""Hidden tests for transfer.py. References are computed here in another way: time steps, random invariants, scipy."""

from __future__ import annotations

import math
import random
from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import minimize
from transfer import (
    Batch,
    Link,
    StepTimes,
    copy_time,
    fit_link,
    gpu_idle,
    link_rate,
    pack_tensors,
    payload_rate,
    prefetch_timeline,
    staged_copy_time,
)

UNIT = Link(alpha_s=0.0, bytes_per_s=1.0)  # one byte per second, no fixed cost


# ---- link_rate and payload_rate ----


@pytest.mark.parametrize(
    ("generation", "lanes", "expected"),
    [(3, 16, 15.7538e9), (4, 8, 15.7538e9), (4, 16, 31.5077e9), (5, 1, 3.93846e9), (5, 16, 63.0154e9)],
)
def test_link_rate_matches_the_table(generation: int, lanes: int, expected: float) -> None:
    assert link_rate(generation, lanes) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(("generation", "lanes"), [(2, 16), (6, 16), (0, 8), (4, 0), (4, 3), (4, 32), (4, -8)])
def test_link_rate_rejects_links_outside_the_table(generation: int, lanes: int) -> None:
    with pytest.raises(ValueError):
        link_rate(generation, lanes)


def test_payload_rate_counts_the_header_as_extra_bytes() -> None:
    assert payload_rate(280.0, 256, 24) == pytest.approx(256.0)
    assert payload_rate(100.0, 64, 0) == pytest.approx(100.0)


@pytest.mark.parametrize("args", [(0.0, 256, 24), (-1.0, 256, 24), (1.0, 0, 24), (1.0, 256, -1), (math.nan, 256, 24)])
def test_payload_rate_rejects_bad_input(args: tuple[float, int, int]) -> None:
    with pytest.raises(ValueError):
        payload_rate(*args)


# ---- copy_time ----


def test_copy_time_is_a_fixed_cost_plus_size_over_rate() -> None:
    link = Link(alpha_s=2.0, bytes_per_s=10.0)
    assert copy_time(1, link) == pytest.approx(2.1)
    assert copy_time(50, link) == pytest.approx(7.0)


def test_copying_nothing_takes_no_time() -> None:
    assert copy_time(0, Link(alpha_s=2.0, bytes_per_s=10.0)) == 0


def test_copy_time_rejects_a_negative_size() -> None:
    with pytest.raises(ValueError):
        copy_time(-1, UNIT)


# ---- fit_link ----

SIZES = [4096, 65536, 2**20, 2**24, 2**30]


def test_fit_recovers_exact_parameters() -> None:
    truth = Link(alpha_s=40e-6, bytes_per_s=13.5e9)
    link = fit_link(SIZES, [truth.alpha_s + m / truth.bytes_per_s for m in SIZES])
    assert link.alpha_s == pytest.approx(truth.alpha_s, rel=1e-6)
    assert link.bytes_per_s == pytest.approx(truth.bytes_per_s, rel=1e-6)


def test_fit_minimises_the_relative_error() -> None:
    seconds = [30e-6, 60e-6, 150e-6, 1.2e-3, 90e-3]
    link = fit_link(SIZES, seconds)
    m, t = np.array(SIZES, dtype=float), np.array(seconds)

    def loss(p: np.ndarray) -> float:
        return float(np.sum((p[0] * 1e-6 / t + p[1] * 1e-10 * m / t - 1) ** 2))

    best = minimize(loss, [10.0, 1.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 5000})
    assert link.alpha_s == pytest.approx(best.x[0] * 1e-6, rel=1e-4)
    assert link.bytes_per_s == pytest.approx(1e10 / best.x[1], rel=1e-4)


def test_fit_keeps_alpha_at_zero_when_the_line_would_cross_below() -> None:
    sizes, seconds = [1, 2, 4], [1.0, 3.0, 7.0]  # exactly 2 m - 1
    link = fit_link(sizes, seconds)
    ratio = np.array(sizes) / np.array(seconds)
    slope = ratio.sum() / (ratio**2).sum()  # minimum of sum((slope * ratio - 1)**2)
    assert link.alpha_s == 0
    assert link.bytes_per_s == pytest.approx(1 / slope)


@pytest.mark.parametrize(
    ("sizes", "seconds"),
    [
        ([1, 2], [1.0]),
        ([], []),
        ([5], [1.0]),
        ([5, 5, 5], [1.0, 1.1, 0.9]),
        ([0, 5], [1.0, 2.0]),
        ([1, 5], [0.0, 2.0]),
        ([1, 5], [-1.0, 2.0]),
        ([1, 5], [1.0, math.nan]),
        ([1, 5], [1.0, math.inf]),
        ([1, 5], [2.0, 1.0]),
        ([1, 2, 3], [1.0, 1.0, 1.0]),
    ],
)
def test_fit_rejects_data_that_cannot_give_a_line(sizes: list[int], seconds: list[float]) -> None:
    with pytest.raises(ValueError):
        fit_link(sizes, seconds)


# ---- staged_copy_time ----


def staged_by_ticks(n: int, chunk: int, buffers: int, fill_rate: int, alpha: int) -> int:
    """Integer clock, one tick at a time. The link moves one byte per tick after alpha ticks."""
    chunks = [min(chunk, n - start) for start in range(0, n, chunk)]
    fill_left = [math.ceil(size / fill_rate) for size in chunks]
    send_left = [alpha + size for size in chunks]
    ticks = filled = sent = 0
    while sent < len(chunks):
        can_send = filled > sent
        can_fill = filled < len(chunks) and filled - sent < buffers
        if can_send:
            send_left[sent] -= 1
        if can_fill:
            fill_left[filled] -= 1
        filled += can_fill and fill_left[filled] == 0
        sent += can_send and send_left[sent] == 0
        ticks += 1
    return ticks


@pytest.mark.parametrize("seed", range(5))
def test_staging_matches_a_clock_that_ticks(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(40):
        fill_rate = rng.choice([1, 2, 4])
        chunk = fill_rate * rng.randint(1, 6)
        n = fill_rate * rng.randint(1, 40)
        buffers, alpha = rng.randint(1, 4), rng.randint(0, 5)
        got = staged_copy_time(n, chunk, buffers, float(fill_rate), Link(float(alpha), 1.0))
        assert got == pytest.approx(staged_by_ticks(n, chunk, buffers, fill_rate, alpha)), (n, chunk, buffers, alpha)


def test_one_buffer_adds_the_two_stages() -> None:
    # 5 chunks of 4 bytes: fill 2 s, send 1 + 4 s, never at the same time
    assert staged_copy_time(20, 4, 1, 2.0, Link(1.0, 1.0)) == pytest.approx(5 * (2 + 5))


def test_two_buffers_run_at_the_pace_of_the_slower_stage() -> None:
    assert staged_copy_time(20, 4, 2, 2.0, Link(1.0, 1.0)) == pytest.approx(2 + 5 * 5)  # sending is slower
    assert staged_copy_time(20, 4, 2, 0.5, UNIT) == pytest.approx(5 * 8 + 4)  # filling is slower


def test_many_small_chunks_approach_the_limits_of_the_lesson() -> None:
    n, link = 10**6, Link(0.0, 13.0)
    serial, overlapped = (n / staged_copy_time(n, 100, buffers, 16.0, link) for buffers in (1, 2))
    assert serial == pytest.approx(1 / (1 / 16 + 1 / 13), rel=1e-3)
    assert overlapped == pytest.approx(13.0, rel=1e-3)


def test_a_short_last_chunk_costs_only_its_own_bytes() -> None:
    assert staged_copy_time(5, 4, 1, 1.0, UNIT) == pytest.approx(10.0)
    assert staged_copy_time(3, 100, 2, 1.0, UNIT) == pytest.approx(6.0)


def test_every_chunk_pays_the_fixed_cost() -> None:
    link = Link(alpha_s=10.0, bytes_per_s=1.0)
    assert staged_copy_time(8, 1, 1, 1e12, link) == pytest.approx(8 * 11)
    assert staged_copy_time(8, 8, 1, 1e12, link) == pytest.approx(18)


def test_staging_nothing_takes_no_time() -> None:
    assert staged_copy_time(0, 4, 2, 1.0, Link(1.0, 1.0)) == 0


@pytest.mark.parametrize(
    "args", [(-1, 4, 1, 1.0), (8, 0, 1, 1.0), (8, 4, 0, 1.0), (8, 4, 1, 0.0), (8, 4, 1, -1.0), (8, 4, 1, math.nan)]
)
def test_staging_rejects_bad_input(args: tuple[int, int, int, float]) -> None:
    with pytest.raises(ValueError):
        staged_copy_time(*args, UNIT)


# ---- pack_tensors ----


def test_pack_aligns_every_offset_but_not_the_end() -> None:
    assert pack_tensors([5, 8, 1], alignment=8, capacity=100) == [Batch((0, 1, 2), (0, 8, 16), 17)]


def test_pack_opens_a_new_batch_only_when_needed() -> None:
    assert pack_tensors([4, 4, 4], alignment=4, capacity=8) == [Batch((0, 1), (0, 4), 8), Batch((2,), (0,), 4)]


def test_pack_counts_the_padding_before_a_tensor() -> None:
    # 5 + 3 bytes would fit in 8, but the second tensor has to start at 8
    assert pack_tensors([5, 3], alignment=8, capacity=8) == [Batch((0,), (0,), 5), Batch((1,), (0,), 3)]


def test_pack_keeps_the_order_and_does_not_look_back() -> None:
    batches = pack_tensors([6, 6, 2, 2], alignment=1, capacity=8)
    assert [batch.tensors for batch in batches] == [(0,), (1, 2), (3,)]


def test_pack_handles_an_alignment_that_is_not_a_power_of_two() -> None:
    assert pack_tensors([4, 1], alignment=3, capacity=10) == [Batch((0, 1), (0, 6), 7)]


def test_pack_of_nothing_is_no_batch() -> None:
    assert pack_tensors([], alignment=8, capacity=8) == []


def test_pack_accepts_a_tensor_that_fills_the_buffer() -> None:
    assert pack_tensors([8, 8], alignment=8, capacity=8) == [Batch((0,), (0,), 8), Batch((1,), (0,), 8)]


@pytest.mark.parametrize("seed", range(3))
def test_pack_invariants_on_random_sizes(seed: int) -> None:
    rng = random.Random(seed)
    sizes = [rng.randint(1, 300) for _ in range(200)]
    batches = pack_tensors(sizes, alignment=64, capacity=1000)
    assert [i for batch in batches for i in batch.tensors] == list(range(len(sizes)))
    for batch in batches:
        ends = [offset + sizes[i] for i, offset in zip(batch.tensors, batch.offsets, strict=True)]
        assert batch.offsets[0] == 0
        assert all(offset % 64 == 0 for offset in batch.offsets)
        assert all(0 <= offset - end < 64 for end, offset in zip(ends, batch.offsets[1:], strict=False))
        assert batch.n_bytes == ends[-1] <= 1000
    for batch, following in pairwise(batches):
        next_start = math.ceil(batch.n_bytes / 64) * 64
        assert next_start + sizes[following.tensors[0]] > 1000, "a tensor that still fitted was moved to a new batch"


@pytest.mark.parametrize(("sizes", "alignment", "capacity"), [([9], 1, 8), ([4, 0], 1, 8), ([-1], 1, 8), ([4], 0, 8)])
def test_pack_rejects_bad_input(sizes: list[int], alignment: int, capacity: int) -> None:
    with pytest.raises(ValueError):
        pack_tensors(sizes, alignment, capacity)


# ---- prefetch_timeline and gpu_idle ----


def test_one_buffer_never_overlaps() -> None:
    steps = prefetch_timeline([2.0, 3.0], [5.0, 1.0], buffers=1)
    assert steps == [StepTimes(0.0, 2.0, 2.0, 7.0), StepTimes(7.0, 10.0, 10.0, 11.0)]


def test_two_buffers_copy_beside_the_computation() -> None:
    steps = prefetch_timeline([2.0] * 3, [5.0] * 3, buffers=2)
    assert steps == [StepTimes(0, 2, 2, 7), StepTimes(2, 4, 7, 12), StepTimes(7, 9, 12, 17)]


def test_a_copy_waits_for_the_memory_of_an_old_step() -> None:
    steps = prefetch_timeline([1.0] * 4, [10.0] * 4, buffers=3)
    assert [step.copy_start for step in steps] == [0, 1, 2, 11]


def test_the_slower_side_sets_the_pace() -> None:
    n = 50
    for copy, compute in [(2.0, 5.0), (5.0, 2.0), (3.0, 3.0)]:
        serial = prefetch_timeline([copy] * n, [compute] * n, buffers=1)[-1].compute_end
        overlapped = prefetch_timeline([copy] * n, [compute] * n, buffers=2)[-1].compute_end
        assert serial == pytest.approx(n * (copy + compute))
        assert overlapped == pytest.approx(n * max(copy, compute) + min(copy, compute))


@pytest.mark.parametrize("buffers", [1, 2, 3, 4])
def test_timeline_starts_everything_as_early_as_the_rules_allow(buffers: int) -> None:
    rng = random.Random(buffers)
    n = 30
    copy = [float(rng.randint(0, 9)) for _ in range(n)]
    compute = [float(rng.randint(0, 9)) for _ in range(n)]
    steps = prefetch_timeline(copy, compute, buffers)
    assert len(steps) == n
    for i, step in enumerate(steps):
        assert step.copy_end - step.copy_start == copy[i]
        assert step.compute_end - step.compute_start == compute[i]
        waits_copy = [0.0] + [steps[i - 1].copy_end] * (i >= 1) + [steps[i - buffers].compute_end] * (i >= buffers)
        waits_compute = [step.copy_end] + [steps[i - 1].compute_end] * (i >= 1)
        assert step.copy_start == max(waits_copy)
        assert step.compute_start == max(waits_compute)


def test_more_buffers_never_make_it_slower() -> None:
    rng = random.Random(1)
    copy = [rng.random() for _ in range(40)]
    compute = [rng.random() for _ in range(40)]
    ends = [prefetch_timeline(copy, compute, buffers)[-1].compute_end for buffers in range(1, 6)]
    assert all(later <= earlier + 1e-12 for earlier, later in pairwise(ends))
    assert ends[1] < ends[0]


def test_idle_counts_the_wait_before_the_first_step() -> None:
    assert gpu_idle(prefetch_timeline([2.0] * 3, [5.0] * 3, buffers=2)) == pytest.approx(2.0)
    assert gpu_idle(prefetch_timeline([2.0] * 3, [5.0] * 3, buffers=1)) == pytest.approx(6.0)


def test_no_steps_have_no_timeline_and_no_idle_time() -> None:
    assert prefetch_timeline([], [], buffers=2) == []
    assert gpu_idle([]) == 0


@pytest.mark.parametrize(
    ("copy", "compute", "buffers"),
    [
        ([1.0], [1.0, 2.0], 2),
        ([1.0], [1.0], 0),
        ([-1.0], [1.0], 1),
        ([1.0], [math.inf], 1),
        ([math.nan], [1.0], 1),
        ([1.0], [-1.0], 1),
    ],
)
def test_timeline_rejects_bad_input(copy: list[float], compute: list[float], buffers: int) -> None:
    with pytest.raises(ValueError):
        prefetch_timeline(copy, compute, buffers)


# ---- all functions ----


def test_inputs_are_not_changed() -> None:
    sizes, seconds, compute = [3, 1, 2], [0.5, 0.2, 0.3], [1.0, 2.0, 3.0]
    fit_link(sizes, seconds)
    pack_tensors(sizes, 2, 4)
    prefetch_timeline(seconds, compute, 2)
    assert (sizes, seconds, compute) == ([3, 1, 2], [0.5, 0.2, 0.3], [1.0, 2.0, 3.0])
