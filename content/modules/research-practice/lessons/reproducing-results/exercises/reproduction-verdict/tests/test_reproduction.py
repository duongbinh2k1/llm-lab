from __future__ import annotations

import math

import numpy as np
import pytest
from reproduction import (
    Components,
    Estimate,
    Plan,
    Verdict,
    evaluate,
    judge,
    paired_interval,
    runs_needed,
    sd_upper_bound,
    variance_components,
    variance_of_mean,
    welch_interval,
)
from scipy import stats

NAN, INF = float("nan"), float("inf")


# --- welch_interval -------------------------------------------------------------------------------------------------


def test_the_published_glu_result() -> None:
    result = welch_interval((1.997, 0.005, 4), (1.944, 0.010, 4))
    assert result.improvement == pytest.approx(0.053), "losses: improvement is baseline minus method"
    assert (result.low, result.high) == pytest.approx((0.0380, 0.0680), abs=2e-4)


@pytest.mark.parametrize("level", [0.8, 0.95, 0.99])
def test_welch_agrees_with_scipy_on_raw_runs(level: float) -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        a, b = rng.normal(2.0, 0.05, rng.integers(2, 9)), rng.normal(1.9, 0.2, rng.integers(2, 9))
        expected = stats.ttest_ind(a, b, equal_var=False).confidence_interval(level)
        result = welch_interval((a.mean(), a.std(ddof=1), len(a)), (b.mean(), b.std(ddof=1), len(b)), level)
        assert (result.low, result.high) == pytest.approx((expected.low, expected.high), rel=1e-7)


def test_one_arm_without_spread_is_allowed() -> None:
    result = welch_interval((2.0, 0.0, 3), (1.0, 0.1, 5))
    half = stats.t.ppf(0.975, 4) * 0.1 / math.sqrt(5)
    assert (result.low, result.high) == pytest.approx((1 - half, 1 + half))


def test_equal_spreads_give_the_classical_degrees_of_freedom() -> None:
    result = welch_interval((2.0, 0.1, 4), (1.9, 0.1, 4))
    half = stats.t.ppf(0.975, 6) * 0.1 * math.sqrt(2 / 4)
    assert (result.low, result.high) == pytest.approx((0.1 - half, 0.1 + half))


@pytest.mark.parametrize(
    ("baseline", "method", "level"),
    [
        ((2.0, INF, 4), (1.9, 0.1, 4), 0.95),
        ((2.0, 0.1, 1), (1.9, 0.1, 4), 0.95),
        ((2.0, 0.1, 4), (1.9, 0.1, 1), 0.95),
        ((2.0, -0.1, 4), (1.9, 0.1, 4), 0.95),
        ((2.0, NAN, 4), (1.9, 0.1, 4), 0.95),
        ((2.0, 0.0, 4), (1.9, 0.0, 4), 0.95),
        ((2.0, 0.1, 4), (1.9, 0.1, 4), 1.0),
    ],
)
def test_welch_refuses(baseline: tuple[float, float, int], method: tuple[float, float, int], level: float) -> None:
    with pytest.raises(ValueError):
        welch_interval(baseline, method, level)


# --- paired_interval ------------------------------------------------------------------------------------------------


def test_pairs_are_matched_by_seed_not_by_position() -> None:
    result = paired_interval({1: 2.0, 2: 3.0, 3: 4.0}, {3: 3.9, 1: 1.8, 2: 2.7})
    half = stats.t.ppf(0.975, 2) * np.std([0.2, 0.3, 0.1], ddof=1) / math.sqrt(3)
    assert result.improvement == pytest.approx(0.2)
    assert (result.low, result.high) == pytest.approx((0.2 - half, 0.2 + half))


def test_the_level_widens_the_interval() -> None:
    baseline, method = {1: 2.0, 2: 3.0, 3: 4.1}, {1: 1.9, 2: 2.7, 3: 4.0}
    narrow, wide = paired_interval(baseline, method, 0.5), paired_interval(baseline, method, 0.99)
    assert wide.high - wide.low > 5 * (narrow.high - narrow.low)


def test_noise_shared_by_both_arms_cancels() -> None:
    rng = np.random.default_rng(0)
    shared = rng.normal(0, 1.0, 10)
    baseline = {seed: 2.0 + shared[seed] for seed in range(10)}
    method = {seed: 1.9 + shared[seed] + rng.normal(0, 0.01) for seed in range(10)}
    result = paired_interval(baseline, method)
    assert result.high - result.low < 0.05, "a seed's own difficulty must not widen the interval"


@pytest.mark.parametrize(
    ("baseline", "method"),
    [
        ({1: 1.0, 2: 1.1, 3: 1.2}, {1: 0.9, 2: 1.0, 4: 1.0}),
        ({1: 1.0, 2: 1.1, 3: 1.2}, {1: 0.9, 2: 1.0}),
        ({1: 1.0, 2: 1.1}, {1: 0.9, 2: 1.0, 3: 1.0}),
        ({1: 1.0}, {1: 0.9}),
    ],
)
def test_paired_refuses_unmatched_or_single_seeds(baseline: dict[int, float], method: dict[int, float]) -> None:
    with pytest.raises(ValueError):
        paired_interval(baseline, method)


def test_two_seeds_are_the_fewest_for_an_interval() -> None:
    result = paired_interval({1: 2.0, 2: 3.0}, {1: 1.9, 2: 2.7})
    half = stats.t.ppf(0.975, 1) * 0.1  # the differences 0.1 and 0.3 have a standard error of 0.1
    assert (result.low, result.high) == pytest.approx((0.2 - half, 0.2 + half))


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_paired_refuses_impossible_levels(level: float) -> None:
    with pytest.raises(ValueError):
        paired_interval({1: 2.0, 2: 3.0}, {1: 1.9, 2: 2.7}, level)


# --- variance_components --------------------------------------------------------------------------------------------


def test_components_of_a_small_grid_by_hand() -> None:
    # row means 2, 6; column means 3, 5; residuals +-0.5
    grid = np.array([[1.5, 2.5], [4.5, 7.5]])
    result = variance_components(grid)
    assert result.residual == pytest.approx(1.0)
    assert result.init == pytest.approx((16.0 - 1.0) / 2)
    assert result.order == pytest.approx((4.0 - 1.0) / 2)


def test_rows_are_inits_and_columns_are_orders() -> None:
    rng = np.random.default_rng(5)
    grid = rng.normal(0, 3.0, (40, 1)) + rng.normal(0, 0.5, (1, 25)) + rng.normal(0, 0.1, (40, 25))
    result = variance_components(grid)
    assert result.init == pytest.approx(9.0, rel=0.5)
    assert result.order == pytest.approx(0.25, rel=0.6)
    assert result.residual == pytest.approx(0.01, rel=0.2)


def test_components_are_unbiased_on_a_rectangular_grid() -> None:
    rng = np.random.default_rng(6)
    results = []
    for _ in range(3000):
        grid = rng.normal(0, 2.0, (3, 1)) + rng.normal(0, 1.5, (1, 7)) + rng.normal(0, 0.5, (3, 7))
        results.append(variance_components(grid))
    assert np.mean([r.init for r in results]) == pytest.approx(4.0, rel=0.1)
    assert np.mean([r.order for r in results]) == pytest.approx(2.25, rel=0.1)
    assert np.mean([r.residual for r in results]) == pytest.approx(0.25, rel=0.05)


def test_a_negative_component_becomes_zero() -> None:
    grid = np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert variance_components(grid) == Components(0.0, 0.0, 4.0)


@pytest.mark.parametrize(
    "grid",
    [
        *(np.ones((1, 5)), np.ones((5, 1)), np.ones(6), np.ones((2, 2, 2))),
        *(np.array([[1.0, bad], [1.0, 2.0]]) for bad in (NAN, INF)),
    ],
)
def test_components_refuse_incomplete_grids(grid: np.ndarray) -> None:
    with pytest.raises(ValueError):
        variance_components(grid)


def test_the_grid_is_not_changed() -> None:
    grid = np.arange(12.0).reshape(3, 4)
    before = grid.copy()
    variance_components(grid)
    assert (grid == before).all()


# --- variance_of_mean -----------------------------------------------------------------------------------------------

PARTS = Components(init=4.0, order=9.0, residual=1.0)


def test_fresh_seeds_divide_every_part() -> None:
    assert variance_of_mean(PARTS, [(i, i) for i in range(5)]) == pytest.approx(14 / 5)


def test_a_fixed_seed_keeps_its_whole_part() -> None:
    assert variance_of_mean(PARTS, [(i, 0) for i in range(5)]) == pytest.approx(4 / 5 + 9 + 1 / 5)
    assert variance_of_mean(PARTS, [(0, i) for i in range(5)]) == pytest.approx(4 + 9 / 5 + 1 / 5)


def test_running_the_same_pair_again_gives_nothing_new() -> None:
    assert variance_of_mean(PARTS, [(3, 8)] * 6) == pytest.approx(14)


def test_uneven_sharing_against_simulation() -> None:
    runs = [(0, 0), (0, 1), (0, 1), (1, 2), (2, 2)]
    rng = np.random.default_rng(1)
    init, order = rng.normal(0, 2.0, (200_000, 3)), rng.normal(0, 3.0, (200_000, 3))
    residual = rng.normal(0, 1.0, (200_000, 3, 3))
    means = np.mean([init[:, i] + order[:, j] + residual[:, i, j] for i, j in runs], axis=0)
    assert variance_of_mean(PARTS, runs) == pytest.approx(means.var(), rel=0.02)


def test_the_mean_of_no_runs() -> None:
    with pytest.raises(ValueError):
        variance_of_mean(PARTS, [])


# --- sd_upper_bound -------------------------------------------------------------------------------------------------


def test_four_runs_can_hide_a_much_larger_spread() -> None:
    assert sd_upper_bound(0.010, 4) == pytest.approx(0.01728, abs=2e-5)
    assert sd_upper_bound(0.010, 100) == pytest.approx(0.0107, abs=2e-4)
    assert sd_upper_bound(0.0, 4) == 0


@pytest.mark.parametrize(("runs", "confidence"), [(3, 0.8), (6, 0.95), (10, 0.5)])
def test_the_bound_holds_as_often_as_promised(runs: int, confidence: float) -> None:
    samples = np.random.default_rng(2).normal(0, 1.0, (4000, runs)).std(axis=1, ddof=1)
    covered = np.mean([sd_upper_bound(float(sd), runs, confidence) >= 1.0 for sd in samples])
    assert covered == pytest.approx(confidence, abs=0.03)


@pytest.mark.parametrize(("sd", "runs", "confidence"), [(0.1, 1, 0.8), (-0.1, 4, 0.8), (INF, 4, 0.8), (0.1, 4, 1.0)])
def test_the_bound_refuses(sd: float, runs: int, confidence: float) -> None:
    with pytest.raises(ValueError):
        sd_upper_bound(sd, runs, confidence)


# --- runs_needed ----------------------------------------------------------------------------------------------------


def test_the_number_of_seeds_by_formula() -> None:
    assert runs_needed(0.02, 0.01, 0.010, limit=100) == 10
    assert runs_needed(0.02, 0.01, 0.0173, limit=100) == 26
    assert runs_needed(0.044, 0.022, 0.0130, limit=100) == 5, "the plan of the lesson"


def test_few_seeds_need_student_quantiles_with_one_degree_less() -> None:
    assert runs_needed(0.02, 0.01, 0.004, limit=100) == 4
    assert runs_needed(0.02, 0.01, 0.004, limit=100, level=0.9, power=0.99) == 6


def test_the_planned_number_reaches_the_promised_power() -> None:
    rng = np.random.default_rng(4)
    n = runs_needed(0.05, 0.02, 0.03, limit=100)
    assert n is not None
    differences = rng.normal(0.05, 0.03, (20_000, n))
    low = differences.mean(axis=1) - stats.t.ppf(0.975, n - 1) * differences.std(axis=1, ddof=1) / math.sqrt(n)
    assert np.mean(low >= 0.02) == pytest.approx(0.8, abs=0.05)


def test_only_the_room_above_the_margin_counts() -> None:
    assert runs_needed(0.05, 0.04, 0.01, limit=100) == runs_needed(0.02, 0.01, 0.01, limit=100)


def test_level_and_power_both_cost_seeds() -> None:
    base = runs_needed(0.02, 0.01, 0.02, limit=500)
    stricter = runs_needed(0.02, 0.01, 0.02, limit=500, level=0.99)
    surer = runs_needed(0.02, 0.01, 0.02, limit=500, power=0.95)
    assert base is not None and stricter is not None and surer is not None
    assert stricter > base and surer > base


def test_a_budget_that_is_too_small_gives_none() -> None:
    assert runs_needed(0.02, 0.01, 0.010, limit=9) is None
    assert runs_needed(0.02, 0.01, 0.010, limit=10) == 10


def test_never_fewer_than_two_seeds() -> None:
    assert runs_needed(1.0, 0.1, 0.0, limit=5) == 2
    assert runs_needed(1.0, 0.1, 0.0, limit=2) == 2


@pytest.mark.parametrize(
    "arguments",
    [(0.01, 0.01, 0.1, 10), (0.01, 0.02, 0.1, 10), (0.02, 0.01, -0.1, 10), (0.02, 0.01, 0.1, 1)],
)
def test_impossible_plans_are_refused(arguments: tuple[float, float, float, int]) -> None:
    with pytest.raises(ValueError):
        runs_needed(*arguments)


@pytest.mark.parametrize("rates", [{"level": 1.0}, {"power": 0.0}])
def test_plans_refuse_impossible_rates(rates: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        runs_needed(0.02, 0.01, 0.1, 10, **rates)


# --- judge ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (0.03, 0.05, Verdict.SUPPORTED),
        (0.02, 0.05, Verdict.SUPPORTED),
        (0.01, 0.05, Verdict.INCONCLUSIVE),
        (0.01, 0.02, Verdict.INCONCLUSIVE),
        (0.005, 0.015, Verdict.TOO_SMALL),
        (-0.01, 0.015, Verdict.TOO_SMALL),
        (-0.01, 0.03, Verdict.INCONCLUSIVE),
        (-0.03, -0.01, Verdict.CONTRADICTED),
        (-0.03, 0.0, Verdict.CONTRADICTED),
    ],
)
def test_the_whole_interval_decides(low: float, high: float, verdict: Verdict) -> None:
    assert judge(Estimate((low + high) / 2, low, high), 0.02) is verdict


@pytest.mark.parametrize("margin", [0.0, -0.01, NAN])
def test_the_margin_must_be_positive(margin: float) -> None:
    with pytest.raises(ValueError):
        judge(Estimate(0.1, 0.0, 0.2), margin)


# --- evaluate -------------------------------------------------------------------------------------------------------

BASELINE = {7: 2.00, 8: 2.10, 9: 2.05, 10: 1.98}
METHOD = {10: 1.93, 9: 2.00, 8: 2.04, 7: 1.96}


def test_a_finished_plan_gets_a_verdict_and_an_interval() -> None:
    report = evaluate(Plan(margin=0.02, runs=4), BASELINE, METHOD)
    assert report.verdict is Verdict.SUPPORTED
    assert report.estimate == paired_interval(BASELINE, METHOD)
    assert report.failed_seeds == []


def test_margin_and_level_of_the_plan_are_used() -> None:
    assert evaluate(Plan(margin=0.045, runs=4), BASELINE, METHOD).verdict is Verdict.INCONCLUSIVE
    assert evaluate(Plan(margin=0.045, runs=4, level=0.5), BASELINE, METHOD).verdict is Verdict.SUPPORTED


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_failed_runs_are_reported_not_dropped(bad: float) -> None:
    report = evaluate(Plan(margin=0.02, runs=4), {**BASELINE, 9: bad}, {**METHOD, 7: bad})
    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.estimate is None
    assert report.failed_seeds == [7, 9]


def test_a_failure_in_one_arm_is_enough() -> None:
    assert evaluate(Plan(margin=0.02, runs=4), BASELINE, {**METHOD, 8: NAN}).failed_seeds == [8]
    assert evaluate(Plan(margin=0.02, runs=4), {**BASELINE, 8: INF}, METHOD).failed_seeds == [8]


def test_a_seed_that_fails_in_both_arms_is_listed_once() -> None:
    report = evaluate(Plan(margin=0.02, runs=4), {**BASELINE, 8: NAN}, {**METHOD, 8: INF})
    assert report.failed_seeds == [8]


@pytest.mark.parametrize("runs", [3, 5])
def test_the_number_of_runs_is_the_planned_one(runs: int) -> None:
    with pytest.raises(ValueError):
        evaluate(Plan(margin=0.02, runs=runs), BASELINE, METHOD)
    with pytest.raises(ValueError):  # a failed run does not excuse a missing or an extra seed
        evaluate(Plan(margin=0.02, runs=runs), BASELINE, {**METHOD, 8: NAN})


def test_both_arms_need_the_same_seeds() -> None:
    with pytest.raises(ValueError):
        evaluate(Plan(margin=0.02, runs=4), BASELINE, {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0})
    with pytest.raises(ValueError):  # a failed run does not excuse unmatched seeds
        evaluate(Plan(margin=0.02, runs=4), {**BASELINE, 7: NAN}, {8: 2.04, 9: 2.00, 10: 1.93, 11: 1.90})


def test_the_runs_are_not_changed() -> None:
    baseline, method = dict(BASELINE), dict(METHOD)
    evaluate(Plan(margin=0.02, runs=4), baseline, method)
    assert baseline == BASELINE and method == METHOD
