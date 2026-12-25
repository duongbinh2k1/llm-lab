import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import least_squares
from step_cost import (
    ModelSpec,
    StepConstants,
    StepWork,
    decode_work,
    fit_constants,
    knee_batch,
    mixed_work,
    predict_generation,
    prefill_work,
    step_time,
    step_work,
)

LLAMA_8B = ModelSpec(8_030_261_248, 128_256, 4_096, 32, 8, 128, tied_embeddings=False)
LLAMA_3B = ModelSpec(3_212_749_824, 128_256, 3_072, 28, 8, 128, tied_embeddings=True)
SMALL = ModelSpec(10_000, 50, 20, 2, 3, 4, tied_embeddings=False)  # tables of 1 000, kv 96 bytes per token
CARD = StepConstants(2e-3, 40e12, 400e9)


def measured_steps(model=LLAMA_3B):
    """Steps on both sides of the knee, with a cache that varies."""
    works = [prefill_work(model, p) for p in (16, 64, 300, 700, 2_000)]
    return works + [
        decode_work(model, [n] * b) for b, n in ((1, 100), (1, 8_000), (8, 3_000), (32, 900), (200, 64), (400, 100))
    ]


# ---------------------------------------------------------------- work counts


def test_untied_tables_by_hand():
    work = step_work(SMALL, tokens=7, logit_rows=2, cached_tokens=5)
    assert work.flops == 2 * 8_000 * 7 + 2 * 1_000 * 2
    assert work.weight_bytes == 2 * 9_000, "the input table is only looked up"
    assert work.cache_bytes == 96 * 5


def test_tied_table_by_hand():
    work = step_work(replace(SMALL, tied_embeddings=True), tokens=7, logit_rows=2, cached_tokens=0)
    assert work.flops == 2 * 9_000 * 7 + 2 * 1_000 * 2
    assert work.weight_bytes == 2 * 10_000, "a tied table is read as the output layer"


def test_bytes_per_element_scales_bytes_only():
    one = step_work(replace(SMALL, bytes_per_element=1), 7, 2, 5)
    two = step_work(SMALL, 7, 2, 5)
    assert (one.flops, 2 * one.weight_bytes, 2 * one.cache_bytes) == (two.flops, two.weight_bytes, two.cache_bytes)


def test_llama_3_8b():
    prefill, decode = prefill_work(LLAMA_8B, 1_000), decode_work(LLAMA_8B, [2_048])
    assert prefill.flops == 2 * 6_979_588_096 * 1_000 + 2 * 525_336_576
    assert decode.weight_bytes == 15_009_849_344
    assert decode.cache_bytes == 131_072 * 2_048
    assert 2 * LLAMA_8B.params * 1_000 / prefill.flops == pytest.approx(1.15, abs=0.005)


def test_prefill_needs_one_row_of_logits():
    assert prefill_work(SMALL, 9) == step_work(SMALL, 9, 1, 0)


def test_decode_sums_contexts_of_different_length():
    assert decode_work(SMALL, [3, 10, 0, 7]) == step_work(SMALL, 4, 4, 20)


def test_mixed_step():
    middle = mixed_work(SMALL, [3, 10], chunk=6, chunk_cached=12, is_last=False)
    last = mixed_work(SMALL, [3, 10], chunk=6, chunk_cached=12, is_last=True)
    assert middle == step_work(SMALL, 8, 2, 25)
    assert last == step_work(SMALL, 8, 3, 25)


def test_mixed_step_reads_the_weights_once():
    decode, chunk = decode_work(LLAMA_8B, [500] * 4), prefill_work(LLAMA_8B, 100)
    both = mixed_work(LLAMA_8B, [500] * 4, 100, 0, is_last=True)
    assert both.flops == decode.flops + chunk.flops
    assert both.weight_bytes == decode.weight_bytes
    assert both.cache_bytes == decode.cache_bytes


def test_mixed_step_without_any_logits_is_an_error():
    with pytest.raises(ValueError):
        mixed_work(SMALL, [], chunk=6, chunk_cached=0, is_last=False)


@pytest.mark.parametrize(("tokens", "rows", "cached"), [(0, 0, 0), (3, 0, 0), (3, 4, 0), (3, 1, -1)])
def test_step_work_errors(tokens, rows, cached):
    with pytest.raises(ValueError):
        step_work(SMALL, tokens, rows, cached)


def test_decode_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        decode_work(SMALL, [])


# ---------------------------------------------------------------- step_time and knee_batch


def test_memory_bound_step_by_hand():
    assert step_time(StepWork(100, 400, 50), StepConstants(1.0, 1_000.0, 100.0)) == pytest.approx(1.0 + 4.0 + 0.5)


def test_compute_bound_step_by_hand():
    got = step_time(StepWork(9_000, 400, 50), StepConstants(1.0, 1_000.0, 100.0))
    assert got == pytest.approx(1.0 + 9.0 + 0.5), "the cache is read after the maximum, also in a compute-bound step"


def test_step_time_never_below_either_part():
    for work in measured_steps():
        seconds = step_time(work, CARD) * (1 + 1e-12)
        assert seconds >= CARD.t0_s + work.flops / CARD.flops_per_s
        assert seconds >= CARD.t0_s + (work.weight_bytes + work.cache_bytes) / CARD.bytes_per_s


def test_one_mixed_step_is_cheaper_than_two_steps():
    cached = [800] * 16
    both = step_time(mixed_work(LLAMA_8B, cached, 512, 0, is_last=True), CARD)
    apart = step_time(decode_work(LLAMA_8B, cached), CARD) + step_time(prefill_work(LLAMA_8B, 512), CARD)
    assert both < apart


@pytest.mark.parametrize("model", [LLAMA_8B, LLAMA_3B, replace(LLAMA_3B, bytes_per_element=1)])
@pytest.mark.parametrize("constants", [CARD, StepConstants(0.0, 989.5e12, 3.35e12), StepConstants(0.0, 1e11, 1e12)])
def test_knee_is_the_smallest_compute_bound_batch(model, constants):
    def is_compute_bound(batch):
        work = decode_work(model, [0] * batch)
        return work.flops / constants.flops_per_s >= work.weight_bytes / constants.bytes_per_s

    batch = knee_batch(model, constants)
    assert is_compute_bound(batch)
    assert batch == 1 or not is_compute_bound(batch - 1)


def test_knee_of_bf16_is_the_machine_balance():
    assert knee_batch(LLAMA_8B, StepConstants(5.0, 989.5e12, 3.35e12)) == math.ceil(989.5e12 / 3.35e12)


# ---------------------------------------------------------------- fit_constants


@pytest.mark.parametrize(
    "truth",
    [
        CARD,
        StepConstants(0.5e-3, 47e12, 300e9),
        StepConstants(8e-3, 20e12, 440e9),
        StepConstants(1e-3, 60e12, 200e9),
        StepConstants(0.0, 47e12, 448e9),
    ],
)
def test_fit_recovers_constants_from_exact_times(truth):
    works = measured_steps()
    fit = fit_constants(works, [step_time(w, truth) for w in works])
    assert fit.constants.t0_s == pytest.approx(truth.t0_s, rel=1e-5, abs=1e-9)
    assert fit.constants.flops_per_s == pytest.approx(truth.flops_per_s, rel=1e-6)
    assert fit.constants.bytes_per_s == pytest.approx(truth.bytes_per_s, rel=1e-6)
    assert fit.worst_error < 1e-6
    expected = [w.flops / truth.flops_per_s >= w.weight_bytes / truth.bytes_per_s for w in works]
    assert list(fit.compute_bound) == expected


def test_fit_does_not_depend_on_the_order_of_the_steps():
    works = measured_steps()
    noise = np.random.default_rng(0).normal(1, 0.04, len(works))
    seconds = [step_time(w, CARD) * e for w, e in zip(works, noise, strict=True)]
    order = np.random.default_rng(1).permutation(len(works))
    a, b = fit_constants(works, seconds), fit_constants([works[i] for i in order], [seconds[i] for i in order])
    assert a.constants.t0_s == pytest.approx(b.constants.t0_s)
    assert a.constants.bytes_per_s == pytest.approx(b.constants.bytes_per_s)
    assert [a.compute_bound[i] for i in order] == list(b.compute_bound)


def relative_errors(works, seconds, constants):
    return np.array([step_time(w, constants) / s - 1 for w, s in zip(works, seconds, strict=True)])


@pytest.mark.parametrize("seed", range(6))
def test_fit_is_as_good_as_a_general_optimiser(seed):
    works = measured_steps()
    noise = np.random.default_rng(seed).normal(1, 0.05, len(works))
    seconds = [step_time(w, CARD) * e for w, e in zip(works, noise, strict=True)]
    fit = fit_constants(works, seconds)
    loss = float((relative_errors(works, seconds, fit.constants) ** 2).sum())
    assert fit.worst_error == pytest.approx(np.abs(relative_errors(works, seconds, fit.constants)).max())

    def residual(p):
        return relative_errors(works, seconds, StepConstants(p[0] * 1e-3, p[1] * 1e12, p[2] * 1e9))

    starts = [(1, 30, 300), (3, 45, 420), (0.5, 60, 380)]
    others = [2 * least_squares(residual, s, bounds=([0, 1, 1], [100, 1e3, 1e4])).cost for s in starts]
    assert loss <= min(others) * 1.02, "another search found clearly better constants"


def test_fit_never_returns_a_negative_constant():
    """With t0 = 0 in truth, noise pushes the unconstrained solution below zero about half the time."""
    works, truth = measured_steps(), StepConstants(0.0, 40e12, 400e9)
    at_zero = 0
    for seed in range(20):
        noise = np.random.default_rng(seed).normal(1, 0.05, len(works))
        fit = fit_constants(works, [step_time(w, truth) * e for w, e in zip(works, noise, strict=True)])
        assert fit.constants.t0_s >= 0
        assert fit.constants.flops_per_s == pytest.approx(truth.flops_per_s, rel=0.15)
        assert fit.constants.bytes_per_s == pytest.approx(truth.bytes_per_s, rel=0.3)
        at_zero += fit.constants.t0_s == 0
    assert at_zero > 0, "a negative t0 is replaced by a fit with t0 = 0"


def test_fit_weighs_relative_errors():
    """One long step 20 % off must not bend the fit of the short ones."""
    works = [*measured_steps(), prefill_work(LLAMA_3B, 30_000)]
    seconds = [step_time(w, CARD) for w in works]
    seconds[-1] *= 1.2
    fit = fit_constants(works, seconds)
    errors = relative_errors(works[:-1], seconds[:-1], fit.constants)
    assert np.abs(errors).max() < 0.1, "least squares on seconds would follow the longest step"


def test_one_batch_size_does_not_determine_the_constants():
    works = [decode_work(LLAMA_3B, [n] * 8) for n in (100, 1_000, 4_000, 8_000)]
    with pytest.raises(ValueError):
        fit_constants(works, [step_time(w, CARD) for w in works])


def test_the_same_step_repeated_does_not_determine_the_constants():
    works = [prefill_work(LLAMA_3B, 500)] * 5
    with pytest.raises(ValueError):
        fit_constants(works, [0.1, 0.11, 0.1, 0.12, 0.1])


@pytest.mark.parametrize("seconds", [[], [0.1], [0.1] * 10 + [0.0], [0.1] * 10 + [-1.0], [0.1] * 10 + [math.nan]])
def test_fit_errors(seconds):
    with pytest.raises(ValueError):
        fit_constants(measured_steps(), seconds)


def test_fit_does_not_change_its_inputs():
    works, seconds = measured_steps(), [step_time(w, CARD) for w in measured_steps()]
    before = list(works), list(seconds)
    fit_constants(works, seconds)
    assert (works, seconds) == before


FEW_STEPS = ((1, 100), (1, 4_000), (32, 500), (80, 200), (150, 60), (300, 50))


def test_steps_that_are_all_compute_bound_still_determine_the_constants():
    works = [decode_work(LLAMA_3B, [n] * b) for b, n in ((200, 64), (200, 900), (300, 100), (400, 30), (400, 500))]
    fit = fit_constants(works, [step_time(w, CARD) for w in works])
    assert fit.constants.bytes_per_s == pytest.approx(CARD.bytes_per_s, rel=1e-5), "read from the cache alone"
    assert fit.constants.flops_per_s == pytest.approx(CARD.flops_per_s, rel=1e-5)
    assert all(fit.compute_bound)


def test_only_the_largest_batch_is_compute_bound():
    sizes = ((1, 100), (1, 8_000), (16, 900), (64, 200), (256, 50), (256, 9))
    works = [decode_work(LLAMA_3B, [n] * b) for b, n in sizes]
    fit = fit_constants(works, [step_time(w, CARD) for w in works])
    assert fit.constants.flops_per_s == pytest.approx(CARD.flops_per_s, rel=1e-5)
    assert fit.compute_bound == (False, False, False, False, True, True)


def test_fit_minimises_squares_and_not_absolute_errors():
    works = [decode_work(LLAMA_3B, [n] * b) for b, n in FEW_STEPS]
    seconds = [0.0184, 0.0200, 0.0230, 0.0212, 0.0300, 0.0557]
    errors = relative_errors(works, seconds, fit_constants(works, seconds).constants)
    assert float(errors @ errors) == pytest.approx(0.0047851, rel=1e-3), "the least absolute error gives 0.0069"


def test_a_threshold_with_a_negative_rate_is_skipped():
    """Another threshold fits these times better, but only with a negative bandwidth."""
    works = [decode_work(LLAMA_3B, [n] * b) for b, n in FEW_STEPS]
    fit = fit_constants(works, [0.0200, 0.0226, 0.0169, 0.0223, 0.0316, 0.0619])
    assert fit.constants.flops_per_s > 0
    assert fit.constants.bytes_per_s > 0


@pytest.mark.parametrize(
    "seconds",
    [
        [0.09, 0.07, 0.05, 0.12, 0.08],  # the more cache, the faster
        [0.300, 0.329, 0.358, 0.200, 0.286],  # the larger batch, the faster
    ],
)
def test_no_threshold_with_positive_rates_is_an_error(seconds):
    works = [decode_work(LLAMA_3B, [n] * b) for b, n in ((200, 0), (200, 500), (200, 1_000), (300, 0), (300, 1_000))]
    with pytest.raises(ValueError):
        fit_constants(works, seconds)


# ---------------------------------------------------------------- predict_generation


def test_generation_is_a_prefill_and_growing_decodes():
    got = predict_generation(LLAMA_3B, CARD, prompt_tokens=700, output_tokens=5)
    assert got.ttft_s == pytest.approx(step_time(prefill_work(LLAMA_3B, 700), CARD))
    assert got.itl_s == pytest.approx([step_time(decode_work(LLAMA_3B, [700 + i]), CARD) for i in range(4)])
    assert got.total_s == pytest.approx(got.ttft_s + sum(got.itl_s))


def test_single_token_needs_no_decode():
    assert tuple(predict_generation(LLAMA_3B, CARD, 10, 1).itl_s) == ()


@pytest.mark.parametrize(("prompt", "output"), [(0, 5), (5, 0)])
def test_generation_errors(prompt, output):
    with pytest.raises(ValueError):
        predict_generation(LLAMA_3B, CARD, prompt, output)


def test_prediction_from_fitted_constants_matches_a_measured_generation():
    """Fitted on the medians in the file; these generations (RTX 5060 Ti, batch 1) were not used by the fit."""
    from step_cost import MEASURED_DECODE, MEASURED_PREFILL, MODEL_3B

    works = [prefill_work(MODEL_3B, p) for p in MEASURED_PREFILL]
    works += [decode_work(MODEL_3B, [n] * batch) for batch, n in MEASURED_DECODE]
    fit = fit_constants(works, [ms / 1e3 for ms in (*MEASURED_PREFILL.values(), *MEASURED_DECODE.values())])
    for prompt, output, seconds in ((300, 200, 4.12), (3_000, 100, 2.52), (6_000, 100, 3.13)):
        got = predict_generation(MODEL_3B, fit.constants, prompt, output)
        assert got.total_s == pytest.approx(seconds, rel=0.12)
