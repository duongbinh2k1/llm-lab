import math
from dataclasses import astuple

import numpy as np
import pytest
from rag_evaluation import (
    Calibration,
    RiskCoverage,
    Statement,
    area_under_risk,
    calibrate_judge,
    citation_scores,
    cohen_kappa,
    corrected_rate,
    decompose,
    interval_coverage,
    outcome_shares,
    pick_threshold,
    risk_coverage,
)


def bits(text):
    return np.array([c == "1" for c in text])


# ---------------------------------------------------------------- decomposition
def test_decomposition_by_hand():
    got = decompose(bits("1100010000"), bits("1111110000"), bits("0000011000"), bits("1110000001"))
    assert got.retrieved == pytest.approx(0.3)
    assert got.gold == pytest.approx(0.6)
    assert got.closed_book == pytest.approx(0.2)
    assert got.hit_rate == pytest.approx(0.4)
    assert got.accuracy_on_hit == pytest.approx(2 / 4)
    assert got.accuracy_on_miss == pytest.approx(1 / 6)
    assert got.retrieval_loss == pytest.approx(0.3)
    assert got.generation_loss == pytest.approx(0.4)


def test_decomposition_identities():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r, g, c, h = (rng.random(37) < p for p in (0.5, 0.8, 0.3, 0.6))
        got = decompose(r, g, c, h)
        assert got.retrieved + got.retrieval_loss + got.generation_loss == pytest.approx(1)
        mixed = got.hit_rate * got.accuracy_on_hit + (1 - got.hit_rate) * got.accuracy_on_miss
        assert mixed == pytest.approx(got.retrieved)


def test_retrieval_loss_may_be_negative():
    assert decompose(bits("11"), bits("10"), bits("00"), bits("11")).retrieval_loss == pytest.approx(-0.5)


def test_decomposition_without_hits_or_without_misses():
    everything = decompose(bits("10"), bits("11"), bits("00"), bits("11"))
    assert everything.accuracy_on_hit == pytest.approx(0.5) and math.isnan(everything.accuracy_on_miss)
    nothing = decompose(bits("10"), bits("11"), bits("00"), bits("00"))
    assert math.isnan(nothing.accuracy_on_hit) and nothing.accuracy_on_miss == pytest.approx(0.5)


def test_decomposition_of_no_questions_is_an_error():
    with pytest.raises(ValueError):
        decompose(bits(""), bits(""), bits(""), bits(""))


def test_every_array_of_the_decomposition_is_checked():
    for wrong in range(4):
        arrays = [bits("10")] * 4
        arrays[wrong] = bits("101")
        with pytest.raises(ValueError):
            decompose(*arrays)


# ---------------------------------------------------------------- outcomes
def test_outcomes_by_hand():
    #                     correct           supported          abstained
    got = outcome_shares(bits("1110001010"), bits("1101100010"), bits("0000000011"))
    assert got.abstained == pytest.approx(0.2)
    assert got.correct_supported == pytest.approx(0.2)
    assert got.correct_unsupported == pytest.approx(0.2)
    assert got.wrong_supported == pytest.approx(0.2)
    assert got.wrong_unsupported == pytest.approx(0.2)


def test_outcomes_tell_the_cells_apart():
    cells = [("1", "1", 1), ("1", "0", 2), ("0", "1", 3), ("0", "0", 4)]
    for correct, supported, position in cells:
        got = astuple(outcome_shares(bits(correct), bits(supported), bits("0")))
        assert got == tuple(float(i == position) for i in range(5))
        assert astuple(outcome_shares(bits(correct), bits(supported), bits("1"))) == (1.0, 0.0, 0.0, 0.0, 0.0)


def test_outcomes_sum_to_one_and_keep_the_inputs():
    rng = np.random.default_rng(1)
    arrays = [rng.random(53) < 0.5 for _ in range(3)]
    copies = [a.copy() for a in arrays]
    assert sum(astuple(outcome_shares(*arrays))) == pytest.approx(1)
    assert all(np.array_equal(a, b) for a, b in zip(arrays, copies, strict=True))


def test_outcomes_error():
    with pytest.raises(ValueError):
        outcome_shares(bits("1"), bits("10"), bits("10"))


# ---------------------------------------------------------------- citations
def needs(*sets):
    """A judge for which a text is supported by any superset of one of `sets`."""

    def supports(passages, text):
        assert isinstance(passages, frozenset) and passages, "called with an empty set"
        return any(set(s) <= passages for s in sets)

    return supports


def test_citation_example_of_the_paper():
    rules = {"s1": [{1}, {2}], "s2": [], "s3": [{4, 5}]}
    recall, precision = citation_scores(
        [Statement("s1", (1, 2)), Statement("s2", (3,)), Statement("s3", (2, 4, 5))],
        lambda passages, text: any(s <= passages for s in rules[text]),
    )
    assert recall == pytest.approx(2 / 3)
    assert precision == pytest.approx(4 / 6)


def test_joint_support_counts_for_every_needed_citation():
    assert citation_scores([Statement("s", (1, 2))], needs({1, 2})) == (1.0, 1.0)
    recall, precision = citation_scores([Statement("s", (1, 2, 3))], needs({1, 2}))
    assert recall == 1.0 and precision == pytest.approx(2 / 3)


def test_redundant_but_sufficient_citations_are_relevant():
    assert citation_scores([Statement("s", (1, 2))], needs({1}, {2})) == (1.0, 1.0)


def test_unsupported_statements_make_their_citations_irrelevant():
    assert citation_scores([Statement("s", (1, 2))], needs({3})) == (0.0, 0.0)


def test_statement_without_citation_lowers_recall_only():
    got = citation_scores([Statement("a", ()), Statement("b", (1,))], needs({1}))
    assert got == (0.5, 1.0)
    assert citation_scores([Statement("a", ())], needs({1})) == (0.0, 0.0)


def test_a_repeated_citation_counts_once():
    recall, precision = citation_scores([Statement("s", (1, 1, 9))], needs({1}))
    assert recall == 1.0 and precision == pytest.approx(0.5)


def test_a_judge_that_is_not_monotonic():
    # alone each passage is enough, together they contradict each other
    assert citation_scores([Statement("s", (1, 2))], lambda p, _: len(p) == 1) == (0.0, 0.0)


def test_citation_error():
    with pytest.raises(ValueError):
        citation_scores([], needs({1}))


# ---------------------------------------------------------------- risk and coverage
def test_curve_by_hand():
    curve = risk_coverage(bits("10110"), np.array([0.6, 0.9, 0.8, 0.7, 0.1]))
    np.testing.assert_allclose(curve.thresholds, [0.9, 0.8, 0.7, 0.6, 0.1])
    np.testing.assert_allclose(curve.coverage, [0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(curve.risk, [1, 1 / 2, 1 / 3, 1 / 4, 2 / 5])
    assert area_under_risk(curve) == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4 + 2 / 5) / 5)


def test_equal_confidences_enter_together():
    curve = risk_coverage(bits("1001"), np.array([0.5, 0.5, 0.9, 0.5]))
    np.testing.assert_allclose(curve.coverage, [0.25, 1.0])
    np.testing.assert_allclose(curve.risk, [1.0, 0.5])
    assert area_under_risk(curve) == pytest.approx(0.25 * 1 + 0.75 * 0.5)


def test_curve_matches_a_direct_count():
    rng = np.random.default_rng(2)
    for _ in range(20):
        correct, confidence = rng.random(60) < 0.6, rng.integers(0, 12, 60) / 10
        curve = risk_coverage(correct, confidence)
        assert list(curve.thresholds) == sorted(set(confidence), reverse=True)
        for t, c, r in zip(curve.thresholds, curve.coverage, curve.risk, strict=True):
            assert c == pytest.approx(np.mean(confidence >= t))
            assert r == pytest.approx(np.mean(~correct[confidence >= t]))


def test_the_order_of_questions_does_not_matter():
    rng = np.random.default_rng(3)
    correct, confidence = rng.random(40) < 0.5, rng.integers(0, 5, 40) / 4
    order = rng.permutation(40)
    a, b = risk_coverage(correct, confidence), risk_coverage(correct[order], confidence[order])
    np.testing.assert_allclose(a.risk, b.risk)


def test_a_perfect_ranking_has_the_smallest_area():
    correct = bits("1110100")
    best = area_under_risk(risk_coverage(correct, correct + np.linspace(0, 0.1, 7)))
    worst = area_under_risk(risk_coverage(correct, ~correct + np.linspace(0, 0.1, 7)))
    flat = area_under_risk(risk_coverage(correct, np.zeros(7)))
    assert best < flat < worst and flat == pytest.approx(3 / 7)


def test_pick_threshold_takes_the_largest_coverage_even_after_a_bump():
    curve = RiskCoverage(np.array([0.9, 0.8, 0.7, 0.6]), np.array([0.1, 0.4, 0.7, 1.0]), np.array([0.0, 0.3, 0.1, 0.2]))
    assert pick_threshold(curve, 0.1) == pytest.approx(0.7)
    assert pick_threshold(curve, 0.05) == pytest.approx(0.9)
    assert pick_threshold(curve, 0.5) == pytest.approx(0.6)
    assert pick_threshold(curve, -0.1) is None


def test_curve_errors():
    with pytest.raises(ValueError):
        risk_coverage(bits("10"), np.array([0.5]))
    with pytest.raises(ValueError):
        risk_coverage(bits("10"), np.array([0.5, np.nan]))


def test_close_and_infinite_confidences_are_still_distinct():
    curve = risk_coverage(bits("1100"), np.array([-1.0, -1.0 - 1e-12, -np.inf, 3.0]))
    assert curve.thresholds.tolist() == [3.0, -1.0, -1.0 - 1e-12, -np.inf]
    np.testing.assert_allclose(curve.risk, [1, 1 / 2, 1 / 3, 1 / 2])


def test_a_threshold_of_zero_is_a_threshold():
    curve = RiskCoverage(np.array([0.5, 0.0]), np.array([0.5, 1.0]), np.array([0.0, 0.1]))
    assert pick_threshold(curve, 0.1) == 0.0


# ---------------------------------------------------------------- kappa
def test_kappa_by_hand():
    # 100 answers: both yes 60, both no 20, 12 and 8 apart -> p_o = 0.8, p_e = 0.72 * 0.68 + 0.28 * 0.32
    first = np.repeat([1, 0, 1, 0], [60, 20, 12, 8])
    second = np.repeat([1, 0, 0, 1], [60, 20, 12, 8])
    expected = 0.72 * 0.68 + 0.28 * 0.32
    assert cohen_kappa(first, second) == pytest.approx((0.8 - expected) / (1 - expected))
    assert cohen_kappa(second, first) == pytest.approx(cohen_kappa(first, second))


def test_kappa_with_several_classes_matches_the_confusion_matrix():
    rng = np.random.default_rng(4)
    first = rng.integers(0, 4, 200)
    second = np.where(rng.random(200) < 0.5, first, rng.integers(0, 5, 200))
    table = np.zeros((5, 5))
    np.add.at(table, (first, second), 1 / 200)
    expected = table.sum(1) @ table.sum(0)
    assert cohen_kappa(first, second) == pytest.approx((np.trace(table) - expected) / (1 - expected))


def test_kappa_extremes():
    assert cohen_kappa(np.array([3, 7, 3]), np.array([3, 7, 3])) == pytest.approx(1)
    assert cohen_kappa(np.array([0, 1]), np.array([1, 0])) == pytest.approx(-1)
    # a judge that always says yes agrees 90 % of the time and knows nothing
    mixed, always = np.array([1] * 9 + [0]), np.ones(10, dtype=np.int64)
    assert cohen_kappa(mixed, always) == pytest.approx(0)
    assert cohen_kappa(always, mixed) == pytest.approx(0)


def test_kappa_errors():
    with pytest.raises(ValueError):
        cohen_kappa(np.array([1, 1]), np.array([1, 1]))
    with pytest.raises(ValueError):
        cohen_kappa(np.array([1, 0]), np.array([1]))


def test_two_constant_raters_who_disagree_have_kappa_zero():
    assert cohen_kappa(np.array([1, 1, 1]), np.array([0, 0, 0])) == pytest.approx(0)


# ---------------------------------------------------------------- calibration and correction
def test_calibration_by_hand():
    got = calibrate_judge(judge=bits("1110110"), human=bits("1111000"))
    assert (got.n_correct, got.n_wrong) == (4, 3)
    assert got.sensitivity == pytest.approx(3 / 4) and got.specificity == pytest.approx(1 / 3)


def test_calibration_errors():
    for human in ("11", "00"):
        with pytest.raises(ValueError):
            calibrate_judge(bits("10"), bits(human))
    with pytest.raises(ValueError):
        calibrate_judge(bits("10"), bits("100"))


def test_corrected_rate_by_hand():
    got = corrected_rate(830, 1000, Calibration(100, 150, 0.9, 0.8))
    assert got.raw == pytest.approx(0.83) and got.estimate == pytest.approx(0.9)
    variance = (0.83 * 0.17 / 1000 + 0.81 * 0.09 / 100 + 0.01 * 0.16 / 150) / 0.49
    assert got.low == pytest.approx(0.9 - 1.959964 * variance**0.5, abs=1e-6)
    assert got.high == pytest.approx(0.9 + 1.959964 * variance**0.5, abs=1e-6)


def test_correction_inverts_the_judge():
    rng = np.random.default_rng(5)
    for _ in range(50):
        truth, s, c = rng.random(), rng.uniform(0.6, 1), rng.uniform(0.6, 1)
        n = 10**9
        accepted = round(n * (truth * s + (1 - truth) * (1 - c)))
        assert corrected_rate(accepted, n, Calibration(10, 20, s, c)).estimate == pytest.approx(truth, abs=1e-6)


def test_a_perfect_judge_leaves_the_rate_and_the_usual_interval():
    got = corrected_rate(30, 100, Calibration(50, 70, 1.0, 1.0))
    half = 1.959964 * (0.3 * 0.7 / 100) ** 0.5
    assert (got.estimate, got.low, got.high) == pytest.approx((0.3, 0.3 - half, 0.3 + half), abs=1e-6)


def test_calibration_noise_stays_when_more_answers_are_judged():
    calibration = Calibration(40, 60, 0.9, 0.8)
    wide, judged_more = corrected_rate(620, 1000, calibration), corrected_rate(620_000, 10**6, calibration)
    calibrated_more = corrected_rate(620, 1000, Calibration(4000, 6000, 0.9, 0.8))
    assert judged_more.high - judged_more.low > 0.8 * (wide.high - wide.low)
    assert calibrated_more.high - calibrated_more.low < 0.5 * (wide.high - wide.low)


def test_an_estimate_above_one_is_clipped_after_the_interval():
    calibration = Calibration(100, 200, 0.9, 0.8)
    high = corrected_rate(950, 1000, calibration)
    # unclipped 0.75 / 0.7; the variance uses the clipped estimate 1
    variance = (0.95 * 0.05 / 1000 + 0.09 / 100) / 0.49
    assert high.estimate == 1.0 and high.high == 1.0
    assert high.low == pytest.approx(0.75 / 0.7 - 1.959964 * variance**0.5, abs=1e-6)


def test_z_sets_the_width():
    calibration = Calibration(500, 400, 0.9, 0.8)
    one, two = (corrected_rate(550, 1000, calibration, z) for z in (1.0, 2.0))
    assert two.high - two.low == pytest.approx(2 * (one.high - one.low))


def test_correction_errors():
    good = Calibration(10, 10, 0.9, 0.8)
    for accepted, judged in ((0, 0), (-1, 5), (6, 5)):
        with pytest.raises(ValueError):
            corrected_rate(accepted, judged, good)
    for s, c in ((0.5, 0.5), (0.25, 0.5)):
        with pytest.raises(ValueError):
            corrected_rate(5, 10, Calibration(10, 10, s, c))


def test_an_estimate_below_zero_keeps_an_interval_around_the_unclipped_value():
    got = corrected_rate(180, 1000, Calibration(100, 200, 0.9, 0.8))
    variance = (0.18 * 0.82 / 1000 + 0.16 / 200) / 0.49  # the clipped estimate is 0
    assert got.estimate == 0.0 and got.low == 0.0
    assert got.high == pytest.approx(-0.02 / 0.7 + 1.959964 * variance**0.5, abs=1e-6)


# ---------------------------------------------------------------- coverage
def replay(true_rate, truth, n_judged, repetitions, seed):
    rng = np.random.default_rng(seed)
    p = true_rate * truth.sensitivity + (1 - true_rate) * (1 - truth.specificity)
    covered = unusable = 0
    for _ in range(repetitions):
        k = rng.binomial(n_judged, p)
        s = rng.binomial(truth.n_correct, truth.sensitivity) / truth.n_correct
        c = rng.binomial(truth.n_wrong, truth.specificity) / truth.n_wrong
        if s + c - 1 <= 0:
            unusable += 1
            continue
        result = corrected_rate(int(k), n_judged, Calibration(truth.n_correct, truth.n_wrong, s, c))
        covered += result.low <= true_rate <= result.high
    return covered / repetitions, unusable / repetitions


def test_coverage_follows_the_stated_draws():
    for truth in (Calibration(80, 50, 0.9, 0.7), Calibration(21, 33, 0.55, 0.52)):
        got = interval_coverage(0.6, truth, 200, 300, np.random.default_rng(6))
        assert got == pytest.approx(replay(0.6, truth, 200, 300, 6))


def test_the_interval_covers_when_the_judge_is_informative():
    coverage, unusable = interval_coverage(0.7, Calibration(200, 200, 0.9, 0.8), 1000, 2000, np.random.default_rng(7))
    assert coverage == pytest.approx(0.95, abs=0.03) and unusable == 0


def test_coverage_breaks_when_the_judge_is_close_to_a_coin():
    coverage, unusable = interval_coverage(0.7, Calibration(100, 100, 0.52, 0.52), 1000, 2000, np.random.default_rng(8))
    assert coverage < 0.8 and unusable > 0.2


def test_coverage_error():
    with pytest.raises(ValueError):
        interval_coverage(0.5, Calibration(10, 10, 0.9, 0.9), 10, 0, np.random.default_rng(0))


def test_the_ends_of_the_interval_belong_to_it():
    perfect = Calibration(20, 20, 1.0, 1.0)
    for rate in (0.0, 1.0):  # every interval is the single point `rate`
        assert interval_coverage(rate, perfect, 50, 10, np.random.default_rng(0)) == (1.0, 0.0)


# ---------------------------------------------------------------- inputs
def test_measurements_leave_their_inputs_alone():
    flags, other = bits("10110"), bits("11010")
    confidence, labels = np.array([0.6, 0.9, 0.8, 0.7, 0.1]), np.array([2, 0, 1, 1, 2])
    arrays = (flags, other, confidence, labels)
    copies = [a.copy() for a in arrays]
    decompose(flags, other, flags, other)
    risk_coverage(flags, confidence)
    cohen_kappa(labels, labels[::-1])
    calibrate_judge(flags, other)
    assert all(np.array_equal(a, b) for a, b in zip(arrays, copies, strict=True))
