import itertools

import numpy as np
import pytest
from compare import benjamini_hochberg, holm, mcnemar_exact, paired_permutation_test, samples_needed
from scipy import stats


def exact_sign_flip_p(d):
    observed = abs(np.mean(d))
    flips = np.array(list(itertools.product((-1.0, 1.0), repeat=len(d))))
    return np.mean(np.abs((flips * d).mean(axis=1)) >= observed - 1e-12)


def correlated_models(rng, n, base=0.8, gain=0.0, spread=2.0):
    difficulty = rng.normal(0, spread, n)
    a = rng.random(n) < 1 / (1 + np.exp(-(base + difficulty)))
    b = rng.random(n) < 1 / (1 + np.exp(-(base + gain + difficulty)))
    return a, b


class TestPermutation:
    def test_follows_the_specified_procedure(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(0, 1, 25), rng.normal(0.3, 1, 25)
        d = b - a
        signs = np.random.default_rng(7).choice((-1.0, 1.0), size=(3000, 25))
        extreme = np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)
        assert paired_permutation_test(a, b, n_perm=3000, seed=7) == pytest.approx((extreme + 1) / 3001)

    def test_approximates_the_exact_test(self):
        d = np.array([1, 1, 1, 0, 1, -1, 1, 0, 1, 1], dtype=float)
        exact = exact_sign_flip_p(d)  # 1 024 sign patterns, enumerated
        got = paired_permutation_test(np.zeros(10), d, n_perm=40_000)
        assert got == pytest.approx(exact, abs=0.01)

    def test_counts_ties_up_to_float_rounding(self):
        # with decimals like 0.1 and 0.3, some sign patterns reach exactly |mean(d)| only up to rounding:
        # 164 of the 256 patterns are extreme with the tolerance, 160 without it
        d = np.array([0.1, 0.0, 0.1, 0.5, -0.2, 0.3, 0.2, -0.5])
        assert exact_sign_flip_p(d) == 164 / 256
        signs = np.random.default_rng(4).choice((-1.0, 1.0), size=(20_000, 8))
        extreme = np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)
        assert paired_permutation_test(np.zeros(8), d, n_perm=20_000, seed=4) == pytest.approx((extreme + 1) / 20_001)

    def test_identical_models_give_p_one(self):
        x = np.array([True, False, True, True])
        assert paired_permutation_test(x, x, n_perm=500) == 1.0

    def test_never_returns_zero(self):
        a = np.zeros(200)
        b = np.ones(200)
        assert paired_permutation_test(a, b, n_perm=999) == pytest.approx(1 / 1000), "(0 + 1) / (n_perm + 1)"

    def test_rejects_at_the_nominal_rate_under_the_null(self):
        rng = np.random.default_rng(2)
        rejections = 0
        trials = 400
        for seed in range(trials):
            a, b = correlated_models(rng, 300)  # same accuracy, only noise
            rejections += paired_permutation_test(a, b, n_perm=999, seed=seed) < 0.05
        # the sign-flip test on 0/1 data is discrete and the +1 makes it conservative: about 0.03 to 0.05
        assert 0.01 <= rejections / trials <= 0.07, f"type I error {rejections / trials:.3f}, expected at most 0.05"

    def test_detects_a_real_paired_difference(self):
        a, b = correlated_models(np.random.default_rng(3), 1000, gain=0.6)
        assert paired_permutation_test(a, b, n_perm=4999) < 0.01

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            paired_permutation_test([1, 0], [1, 0, 1])
        with pytest.raises(ValueError):
            paired_permutation_test([1, 0], [1, 1], n_perm=0)


class TestMcNemar:
    def test_counts_and_matches_scipy_binomtest(self):
        a = np.array([1] * 40 + [1] * 30 + [0] * 15 + [0] * 15, dtype=bool)
        b = np.array([1] * 40 + [0] * 30 + [1] * 15 + [0] * 15, dtype=bool)
        only_a, only_b, p = mcnemar_exact(a, b)
        assert (only_a, only_b) == (30, 15)
        assert p == pytest.approx(stats.binomtest(15, 45, 0.5).pvalue, rel=1e-12)
        assert p == pytest.approx(0.0356978035551946, rel=1e-9)

    @pytest.mark.parametrize(("only_a", "only_b"), [(0, 0), (3, 3), (0, 9), (12, 1), (50, 50), (61, 40)])
    def test_agrees_with_binomtest_everywhere(self, only_a, only_b):
        a = np.array([1] * only_a + [0] * only_b + [1, 0], dtype=int)
        b = np.array([0] * only_a + [1] * only_b + [1, 0], dtype=int)
        expected = 1.0 if only_a + only_b == 0 else stats.binomtest(only_b, only_a + only_b, 0.5).pvalue
        assert mcnemar_exact(a, b) == (only_a, only_b, pytest.approx(expected, rel=1e-12))

    def test_agreeing_items_do_not_matter(self):
        base = mcnemar_exact([1, 0, 1, 0, 1], [0, 1, 0, 0, 0])
        padded = mcnemar_exact([1, 0, 1, 0, 1] + [1] * 500 + [0] * 300, [0, 1, 0, 0, 0] + [1] * 500 + [0] * 300)
        assert base == padded

    @pytest.mark.parametrize(("a", "b"), [([1, 0], [1]), ([1, 2], [1, 0]), ([], [])])
    def test_rejects_bad_input(self, a, b):
        with pytest.raises(ValueError):
            mcnemar_exact(a, b)


def holm_reference(p):
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


PVALUES = [0.001, 0.008, 0.012, 0.030, 0.041, 0.20, 0.35, 0.62]


class TestCorrections:
    def test_holm_on_the_lesson_example(self):
        expected = [0.008, 0.056, 0.072, 0.15, 0.164, 0.6, 0.7, 0.7]
        assert holm(PVALUES) == pytest.approx(expected)

    def test_bh_on_the_lesson_example(self):
        expected = [0.008, 0.032, 0.032, 0.06, 0.0656, 0.26666666666666666, 0.4, 0.62]
        assert benjamini_hochberg(PVALUES) == pytest.approx(expected)

    def test_random_inputs_in_any_order(self):
        rng = np.random.default_rng(4)
        for size in (1, 2, 5, 40):
            p = rng.random(size) ** 3
            p[rng.random(size) < 0.2] = p[0]  # ties
            assert holm(p) == pytest.approx(holm_reference(p.tolist()))
            assert benjamini_hochberg(p) == pytest.approx(stats.false_discovery_control(p))

    def test_preserve_input_order_and_bounds(self):
        p = np.array([0.5, 0.01, 0.9, 0.02])
        for adjust in (holm, benjamini_hochberg):
            adjusted = adjust(p)
            assert adjusted.shape == p.shape
            assert np.all(adjusted >= p) and np.all(adjusted <= 1.0)
            assert np.argsort(adjusted, kind="stable").tolist() == np.argsort(p, kind="stable").tolist()
        assert p.tolist() == [0.5, 0.01, 0.9, 0.02], "inputs are not modified"

    def test_bh_rejects_more_than_holm(self):
        assert np.sum(benjamini_hochberg(PVALUES) < 0.05) == 3
        assert np.sum(holm(PVALUES) < 0.05) == 1

    @pytest.mark.parametrize("bad", [[], [0.5, 1.2], [-0.1], [float("nan")], [[0.1, 0.2]]])
    def test_reject_bad_input(self, bad):
        for adjust in (holm, benjamini_hochberg):
            with pytest.raises(ValueError):
                adjust(bad)


class TestSampleSize:
    @pytest.mark.parametrize(("p1", "p2", "n"), [(0.70, 0.72, 8077), (0.70, 0.75, 1248), (0.70, 0.80, 291)])
    def test_lesson_values(self, p1, p2, n):
        assert samples_needed(p1, p2) == n
        assert samples_needed(p2, p1) == n, "direction does not matter"

    def test_stricter_targets_need_more_samples(self):
        base = samples_needed(0.7, 0.75)
        assert samples_needed(0.7, 0.75, alpha=0.01) > base
        assert samples_needed(0.7, 0.75, power=0.9) > base

    def test_reaches_the_promised_power(self):
        rng = np.random.default_rng(5)
        n = samples_needed(0.7, 0.8)
        a = rng.binomial(n, 0.7, 20_000) / n
        b = rng.binomial(n, 0.8, 20_000) / n
        se = np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
        assert np.mean(np.abs(b - a) > 1.959963984540054 * se) == pytest.approx(0.8, abs=0.02)

    @pytest.mark.parametrize(
        ("p1", "p2", "alpha", "power"),
        [
            (0.7, 0.7, 0.05, 0.8),
            (0, 0.5, 0.05, 0.8),
            (0.5, 1, 0.05, 0.8),
            (-0.1, 0.5, 0.05, 0.8),
            (0.5, 0.6, 1, 0.8),
            (0.5, 0.6, 0, 0.8),
            (0.5, 0.6, 0.05, 1.0),
            (0.5, 0.6, 0.05, 0),
            (0.5, 0.6, 0.05, -0.2),
        ],
    )
    def test_rejects_bad_input(self, p1, p2, alpha, power):
        with pytest.raises(ValueError):
            samples_needed(p1, p2, alpha, power)
