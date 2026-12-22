import ast
from math import comb
from pathlib import Path

import numpy as np
import pytest
from metrics import (
    PRF,
    CalibrationReport,
    average_precision,
    average_ranks,
    brier_score,
    calibration_report,
    confusion_matrix,
    cost_optimal_threshold,
    log_loss,
    pass_at_k,
    precision_recall_f1,
    roc_auc,
    roc_curve,
)

# 3 classes; rows true, columns predicted
CM = np.array([[50, 3, 2], [10, 20, 0], [5, 5, 5]])


def scored(seed=0, n=400, prevalence=0.3, shift=1.0, round_to=None):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    s = rng.normal(size=n) + shift * y
    return y, (np.round(s, round_to) if round_to is not None else s)


def brute_auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    diff = pos[:, None] - neg[None, :]
    return (np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size


def brute_ap(y, s):
    total, prev_recall = 0.0, 0.0
    for t in np.unique(s)[::-1]:
        pred = s >= t
        tp = np.sum(pred & (y == 1))
        recall = tp / y.sum()
        total += (recall - prev_recall) * tp / pred.sum()
        prev_recall = recall
    return total


class TestConfusionMatrix:
    def test_counts_every_pair(self):
        t = np.array([0, 0, 1, 2, 2, 2, 1])
        p = np.array([0, 1, 1, 2, 0, 2, 1])
        cm = confusion_matrix(t, p, 3)
        want = np.zeros((3, 3), dtype=int)
        for a, b in zip(t, p, strict=True):
            want[a, b] += 1
        np.testing.assert_array_equal(cm, want)
        assert np.issubdtype(cm.dtype, np.integer)

    def test_keeps_classes_that_never_appear(self):
        assert confusion_matrix([0, 0], [0, 0], 3).shape == (3, 3)

    @pytest.mark.parametrize(
        ("t", "p", "k"), [([0, 3], [0, 1], 3), ([0, -1], [0, 1], 3), ([0, 1], [0], 2), ([], [], 2), ([0, 1], [0, 1], 1)]
    )
    def test_rejects_bad_labels(self, t, p, k):
        with pytest.raises(ValueError):
            confusion_matrix(t, p, k)


class TestPrecisionRecallF1:
    def test_per_class_values(self):
        prf = precision_recall_f1(CM, None)
        np.testing.assert_allclose(prf.precision, [50 / 65, 20 / 28, 5 / 7])
        np.testing.assert_allclose(prf.recall, [50 / 55, 20 / 30, 5 / 15])
        p, r = prf.precision, prf.recall
        np.testing.assert_allclose(prf.f1, 2 * p * r / (p + r))

    def test_macro_averages_per_class_f1_not_f1_of_means(self):
        per = precision_recall_f1(CM, None)
        macro = precision_recall_f1(CM, "macro")
        assert isinstance(macro, PRF)
        assert macro.f1 == pytest.approx(np.mean(per.f1))
        p, r = np.mean(per.precision), np.mean(per.recall)
        assert macro.f1 != pytest.approx(2 * p * r / (p + r))

    def test_weighted_uses_true_class_counts(self):
        per = precision_recall_f1(CM, None)
        w = np.array([55, 30, 15]) / 100
        got = precision_recall_f1(CM, "weighted")
        assert got.precision == pytest.approx(w @ per.precision)
        assert got.f1 == pytest.approx(w @ per.f1)

    def test_micro_equals_accuracy_for_single_label_data(self):
        got = precision_recall_f1(CM, "micro")
        acc = np.trace(CM) / CM.sum()
        assert got.precision == pytest.approx(acc) and got.recall == pytest.approx(acc) and got.f1 == pytest.approx(acc)

    def test_class_never_predicted_scores_zero_instead_of_nan(self):
        prf = precision_recall_f1([[5, 0], [3, 0]], None)
        assert prf.precision[1] == 0.0 and prf.f1[1] == 0.0 and np.isfinite(prf.f1).all()

    @pytest.mark.parametrize(("cm", "average"), [(CM, "average"), ([[1, 2, 3]], "macro"), ([[0, 0], [0, 0]], "macro")])
    def test_rejects_bad_input(self, cm, average):
        with pytest.raises(ValueError):
            precision_recall_f1(cm, average)


def test_average_ranks_share_the_mean_rank_of_a_tie():
    np.testing.assert_allclose(average_ranks([0.4, 0.1, 0.4, 0.9, 0.4]), [3.0, 1.0, 3.0, 5.0, 3.0])
    rng = np.random.default_rng(15)
    v = rng.integers(0, 6, 200).astype(float)
    want = np.array([np.sum(v < x) + (np.sum(v == x) + 1) / 2 for x in v])
    np.testing.assert_allclose(average_ranks(v), want)


class TestRocAuc:
    @pytest.mark.parametrize(("seed", "round_to"), [(0, None), (1, 0), (2, 1), (3, None)])
    def test_matches_pairwise_comparison_with_ties(self, seed, round_to):
        y, s = scored(seed, round_to=round_to)
        assert roc_auc(y, s) == pytest.approx(brute_auc(y, s), abs=1e-12)

    def test_hand_example(self):
        # positive 0.8 beats both negatives, positive 0.4 ties one negative and beats the other: (2 + 1.5) / 4
        assert roc_auc([1, 1, 0, 0], [0.8, 0.4, 0.4, 0.1]) == pytest.approx(0.875)

    def test_invariant_to_monotone_transforms_and_flips_with_negation(self):
        y, s = scored(4)
        auc = roc_auc(y, s)
        assert roc_auc(y, np.exp(s)) == pytest.approx(auc)
        assert roc_auc(y, -s) == pytest.approx(1 - auc)
        assert roc_auc(y, np.zeros_like(s)) == pytest.approx(0.5)

    def test_rejects_a_single_class_and_bad_labels(self):
        with pytest.raises(ValueError):
            roc_auc([1, 1, 1], [0.1, 0.2, 0.3])
        with pytest.raises(ValueError):
            roc_auc([0, 2], [0.1, 0.2])
        with pytest.raises(ValueError):
            roc_auc([0, 1], [0.1, np.nan])


class TestRocCurve:
    def test_points_match_direct_counts(self):
        y, s = scored(5, n=60, round_to=1)
        fpr, tpr, thr = roc_curve(y, s)
        assert thr[0] == np.inf and fpr[0] == 0 and tpr[0] == 0 and fpr[-1] == 1 and tpr[-1] == 1
        np.testing.assert_array_equal(thr[1:], np.unique(s)[::-1])
        for f, t, h in zip(fpr, tpr, thr, strict=True):
            pred = s >= h
            assert f == pytest.approx(np.mean(pred[y == 0])) and t == pytest.approx(np.mean(pred[y == 1]))

    def test_trapezoid_area_equals_auc(self):
        y, s = scored(6, round_to=1)
        fpr, tpr, _ = roc_curve(y, s)
        assert np.trapezoid(tpr, fpr) == pytest.approx(roc_auc(y, s))


class TestAveragePrecision:
    @pytest.mark.parametrize(("seed", "round_to"), [(0, None), (7, 0), (8, 1)])
    def test_matches_threshold_by_threshold_reference(self, seed, round_to):
        y, s = scored(seed, round_to=round_to)
        assert average_precision(y, s) == pytest.approx(brute_ap(y, s), abs=1e-12)

    def test_hand_example(self):
        # ranks: + (P=1, R=1/2), - , + (P=2/3, R=1): AP = 1/2 * 1 + 1/2 * 2/3
        assert average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx(0.5 + 1 / 3)

    def test_random_scores_give_roughly_the_prevalence(self):
        rng = np.random.default_rng(9)
        y = (rng.random(20000) < 0.05).astype(int)
        assert average_precision(y, rng.random(20000)) == pytest.approx(0.05, abs=0.01)

    def test_rejects_no_positive(self):
        with pytest.raises(ValueError):
            average_precision([0, 0], [0.3, 0.4])


class TestCalibration:
    def test_bins_and_ece_match_a_manual_loop(self):
        rng = np.random.default_rng(10)
        p = rng.random(500)
        y = (rng.random(500) < p**2).astype(int)
        rep = calibration_report(y, p, n_bins=10)
        assert isinstance(rep, CalibrationReport)
        idx = np.minimum((p * 10).astype(int), 9)
        ece = 0.0
        for b in range(10):
            m = idx == b
            assert rep.counts[b] == m.sum()
            assert rep.accuracy[b] == pytest.approx(y[m].mean()) and rep.confidence[b] == pytest.approx(p[m].mean())
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
        assert rep.ece == pytest.approx(ece)

    def test_probability_one_goes_to_the_last_bin_and_empty_bins_are_nan(self):
        rep = calibration_report([1, 1, 0], [1.0, 0.95, 0.0], n_bins=4)
        assert rep.counts.tolist() == [1, 0, 0, 2]
        assert np.isnan(rep.accuracy[1]) and np.isnan(rep.confidence[2])
        assert rep.ece == pytest.approx((1 / 3) * 0 + (2 / 3) * abs(1 - 0.975))

    def test_overconfidence_raises_ece_and_scores_but_not_auc(self):
        rng = np.random.default_rng(11)
        z = rng.normal(0, 1.5, 20000)
        y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(int)
        good, over = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-2 * z))
        assert calibration_report(y, good).ece < 0.02
        assert calibration_report(y, over).ece > 0.05
        assert brier_score(y, good) < brier_score(y, over) and log_loss(y, good) < log_loss(y, over)
        assert roc_auc(y, good) == pytest.approx(roc_auc(y, over))

    def test_rejects_bad_probabilities_and_bins(self):
        with pytest.raises(ValueError):
            calibration_report([0, 1], [0.2, 1.2])
        with pytest.raises(ValueError):
            calibration_report([0, 1], [0.2, 0.3], n_bins=0)


class TestScoringRules:
    def test_brier_hand_value(self):
        assert brier_score([1, 0, 1], [0.9, 0.2, 0.4]) == pytest.approx((0.01 + 0.04 + 0.36) / 3)

    def test_log_loss_hand_value_and_clipping(self):
        assert log_loss([1, 0], [0.8, 0.25]) == pytest.approx(-(np.log(0.8) + np.log(0.75)) / 2)
        assert log_loss([1], [0.0]) == pytest.approx(-np.log(1e-15))
        assert np.isfinite(log_loss([0], [1.0]))


def brute_cost(y, s, cfp, cfn):
    best = (np.inf, np.inf)
    for t in sorted(set(s.tolist()) | {np.inf}, reverse=True):
        pred = s >= t
        cost = cfp * np.sum(pred & (y == 0)) + cfn * np.sum(~pred & (y == 1))
        if cost < best[1]:
            best = (t, cost)
    return best


class TestCostThreshold:
    @pytest.mark.parametrize(("cfp", "cfn"), [(1.0, 1.0), (1.0, 10.0), (5.0, 1.0)])
    def test_matches_exhaustive_search(self, cfp, cfn):
        y, s = scored(12, n=300, prevalence=0.15, round_to=1)
        t, cost = cost_optimal_threshold(y, s, cfp, cfn)
        want_t, want_cost = brute_cost(y, s, cfp, cfn)
        assert cost == pytest.approx(want_cost) and t == want_t

    def test_expensive_misses_lower_the_threshold(self):
        y, s = scored(13, n=500, prevalence=0.2)
        assert cost_optimal_threshold(y, s, 1.0, 20.0)[0] < cost_optimal_threshold(y, s, 1.0, 1.0)[0]

    def test_free_false_negatives_mean_predict_nothing(self):
        assert cost_optimal_threshold([0, 1, 0], [0.2, 0.9, 0.5], 1.0, 0.0) == (np.inf, 0.0)

    def test_rejects_negative_cost(self):
        with pytest.raises(ValueError):
            cost_optimal_threshold([0, 1], [0.1, 0.2], -1.0, 1.0)


class TestPassAtK:
    @pytest.mark.parametrize(
        ("n", "c", "k"), [(10, 2, 5), (20, 1, 1), (200, 13, 10), (50, 0, 7), (5, 5, 5), (10, 7, 4)]
    )
    def test_matches_the_binomial_formula(self, n, c, k):
        want = 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)
        assert pass_at_k(n, c, k) == pytest.approx(want, rel=1e-12, abs=1e-15)

    def test_k_one_is_the_fraction_correct(self):
        assert pass_at_k(37, 11, 1) == pytest.approx(11 / 37)

    def test_large_n_does_not_overflow(self):
        value = pass_at_k(2000, 3, 100)
        assert 0 < value < 1 and value == pytest.approx(1 - np.prod([(2000 - 100 - i) / (2000 - i) for i in range(3)]))

    def test_is_unbiased_while_the_plug_in_estimate_is_not(self):
        n, k, p = 20, 10, 0.1
        weights = [comb(n, c) * p**c * (1 - p) ** (n - c) for c in range(n + 1)]
        unbiased = sum(w * pass_at_k(n, c, k) for c, w in enumerate(weights))
        plug_in = sum(w * (1 - (1 - c / n) ** k) for c, w in enumerate(weights))
        assert unbiased == pytest.approx(1 - (1 - p) ** k) and plug_in < unbiased - 0.05

    @pytest.mark.parametrize(("n", "c", "k"), [(10, 11, 1), (10, -1, 1), (10, 2, 0), (10, 2, 11)])
    def test_rejects_impossible_counts(self, n, c, k):
        with pytest.raises(ValueError):
            pass_at_k(n, c, k)


def test_functions_do_not_modify_their_inputs():
    y, s = scored(14, n=100, round_to=1)
    p = 1 / (1 + np.exp(-s))
    cm = CM.copy()
    copies = y.copy(), s.copy(), p.copy()
    roc_auc(y, s)
    roc_curve(y, s)
    average_precision(y, s)
    calibration_report(y, p)
    brier_score(y, p)
    log_loss(y, p)
    cost_optimal_threshold(y, s, 1.0, 3.0)
    precision_recall_f1(cm, "weighted")
    for original, copy in zip((y, s, p), copies, strict=True):
        np.testing.assert_array_equal(original, copy)
    np.testing.assert_array_equal(cm, CM)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "metrics.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "numpy", "typing"}, f"do not import {sorted(modules)}"


def test_rejects_float_labels():
    with pytest.raises(ValueError):
        confusion_matrix([0.0, 1.0], [0, 1], 2)


def test_rejects_negative_counts():
    with pytest.raises(ValueError):
        precision_recall_f1([[3, -1], [0, 2]], "macro")


def test_weighted_recall_uses_true_class_counts():
    per = precision_recall_f1(CM, None)
    assert precision_recall_f1(CM, "weighted").recall == pytest.approx(np.array([55, 30, 15]) / 100 @ per.recall)


def test_macro_counts_a_class_absent_from_truth_and_predictions():
    got = precision_recall_f1([[4, 1, 0], [2, 3, 0], [0, 0, 0]], "macro")
    assert got.recall == pytest.approx((4 / 5 + 3 / 5 + 0) / 3)


@pytest.mark.parametrize(("cfp", "cfn"), [(np.inf, 1.0), (1.0, np.nan)])
def test_rejects_non_finite_costs(cfp, cfn):
    with pytest.raises(ValueError):
        cost_optimal_threshold([0, 1], [0.1, 0.2], cfp, cfn)


def test_pass_at_k_when_exactly_k_samples_fail():
    assert pass_at_k(10, 6, 4) == pytest.approx(1 - 1 / comb(10, 4), rel=1e-12)


def test_bin_index_uses_floor_of_p_times_n_bins():
    rep = calibration_report([0, 0, 0], [0.7, 0.3, 0.6], n_bins=10)  # 0.7 * 10 = 7.000000000000001
    assert rep.counts.tolist() == [0, 0, 0, 1, 0, 0, 1, 1, 0, 0]
