import numpy as np
import pytest
from error_bars import bootstrap_ci, clustered_mean_ci, mean_ci, paired_difference, wilson_interval
from scipy import stats


def wald(k, n, z=1.959963984540054):
    p = k / n
    half = z * np.sqrt(p * (1 - p) / n)
    return p - half, p + half


class TestWilson:
    @pytest.mark.parametrize(("k", "n"), [(0, 20), (1, 20), (7, 13), (62, 100), (310, 500), (20, 20), (999, 1000)])
    @pytest.mark.parametrize("level", [0.9, 0.95, 0.99])
    def test_matches_scipy(self, k, n, level):
        expected = stats.binomtest(k, n).proportion_ci(confidence_level=level, method="wilson")
        low, high = wilson_interval(k, n, level)
        assert (low, high) == pytest.approx((expected.low, expected.high), abs=1e-12)
        assert 0.0 <= low <= high <= 1.0, "exactly inside [0, 1], with no rounding spill"

    @pytest.mark.parametrize(("k", "n", "level"), [(0, 9, 0.9), (16, 16, 0.95), (0, 37, 0.99), (123, 123, 0.9)])
    def test_clips_rounding_spill_at_the_edges(self, k, n, level):
        low, high = wilson_interval(k, n, level)
        assert 0.0 <= low and high <= 1.0

    def test_never_collapses_at_zero_or_n(self):
        low, high = wilson_interval(0, 20)
        assert low == 0.0 and high == pytest.approx(0.16112515805281938), "0/20 still leaves room up to 16 %"
        low, high = wilson_interval(20, 20)
        assert high == 1.0 and low == pytest.approx(1 - 0.16112515805281938)

    def test_keeps_its_coverage_where_wald_breaks(self):
        rng = np.random.default_rng(7)
        n, p = 50, 0.02
        ks = rng.binomial(n, p, 4000)
        covered = np.mean([lo <= p <= hi for lo, hi in (wilson_interval(int(k), n) for k in ks)])
        wald_lo, wald_hi = wald(ks, n)
        assert covered > 0.9, f"Wilson covered {covered:.3f} of the time"
        assert np.mean((wald_lo <= p) & (p <= wald_hi)) < 0.7, "the test data must break Wald"

    @pytest.mark.parametrize(
        ("k", "n", "level"), [(-1, 10, 0.95), (11, 10, 0.95), (0, 0, 0.95), (3, 10, 1.0), (3, 10, 0)]
    )
    def test_rejects_bad_input(self, k, n, level):
        with pytest.raises(ValueError):
            wilson_interval(k, n, level)


class TestMeanCi:
    def test_matches_scipy_t_interval(self):
        x = np.random.default_rng(1).lognormal(0, 1, 12)
        expected = stats.t.interval(0.9, 11, loc=x.mean(), scale=stats.sem(x))
        assert mean_ci(x, 0.9) == pytest.approx((x.mean(), *expected), rel=1e-12)

    def test_small_samples_use_t_not_z(self):
        mean, low, high = mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
        assert mean - low == pytest.approx(high - mean), "symmetric around the mean"
        assert mean == 3.0
        assert high - mean == pytest.approx(2.7764451051977987 * np.sqrt(2.5 / 5)), "t with 4 degrees of freedom"

    def test_accepts_lists_and_does_not_modify_input(self):
        x = np.array([3.0, 1.0, 2.0])
        mean_ci(x)
        assert x.tolist() == [3.0, 1.0, 2.0]
        assert mean_ci([3.0, 1.0, 2.0]) == mean_ci(x)

    @pytest.mark.parametrize("level", [0.0, 1.0, 1.5, -0.1])
    def test_every_interval_rejects_a_bad_level(self, level):
        x = [1.0, 0.0, 1.0, 1.0]
        with pytest.raises(ValueError):
            mean_ci(x, level)
        with pytest.raises(ValueError):
            clustered_mean_ci(x, ["a", "a", "b", "b"], level)
        with pytest.raises(ValueError):
            paired_difference(x, x[::-1], level)

    def test_no_function_modifies_its_input(self):
        x = np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2])
        y = np.array([0.2, 0.8, 0.4, 0.6, 0.1, 0.9])
        groups = np.array([2, 0, 1, 2, 0, 1])
        before = (x.copy(), y.copy(), groups.copy())
        clustered_mean_ci(x, groups)
        paired_difference(x, y)
        bootstrap_ci(x, np.median, n_boot=50)
        assert all(np.array_equal(u, v) for u, v in zip((x, y, groups), before, strict=True))

    @pytest.mark.parametrize("bad", [[1.0], [], [[1.0, 2.0]], [1.0, float("nan")]])
    def test_rejects_bad_input(self, bad):
        with pytest.raises(ValueError):
            mean_ci(bad)


def cluster_se_reference(x, groups):
    mean = x.mean()
    sums = {}
    for value, group in zip(x, groups, strict=True):
        sums[group] = sums.get(group, 0.0) + value - mean
    return np.sqrt(sum(s * s for s in sums.values())) / len(x)


def make_clustered(rng, passages=100, per_passage=10, spread=1.2):
    effect = rng.normal(0, spread, passages)
    p = 1 / (1 + np.exp(-(0.5 + effect)))
    correct = (rng.random((passages, per_passage)) < p[:, None]).astype(float)
    return correct.ravel(), np.repeat([f"passage-{i}" for i in range(passages)], per_passage)


class TestClustered:
    def test_matches_the_formula(self):
        rng = np.random.default_rng(2)
        x, groups = make_clustered(rng, passages=30, per_passage=7)
        order = rng.permutation(x.size)  # clusters need not be contiguous
        x, groups = x[order], groups[order]
        mean, low, high = clustered_mean_ci(x, groups, 0.9)
        assert mean == pytest.approx(x.mean())
        assert (high - low) / 2 == pytest.approx(stats.norm.ppf(0.95) * cluster_se_reference(x, groups), rel=1e-10)

    def test_singleton_clusters_give_the_iid_standard_error(self):
        x = np.random.default_rng(3).random(50)
        _, low, high = clustered_mean_ci(x, np.arange(50))
        assert (high - low) / 2 == pytest.approx(1.959963984540054 * x.std(ddof=0) / np.sqrt(50), rel=1e-10)

    def test_covers_where_the_naive_interval_does_not(self):
        rng = np.random.default_rng(4)
        truth = np.mean(1 / (1 + np.exp(-(0.5 + rng.normal(0, 1.2, 2_000_000)))))
        hits_clustered = hits_naive = 0
        trials = 400
        for _ in range(trials):
            x, groups = make_clustered(rng)
            _, low, high = clustered_mean_ci(x, groups)
            hits_clustered += low <= truth <= high
            half = 1.959963984540054 * x.std(ddof=0) / np.sqrt(x.size)
            hits_naive += abs(x.mean() - truth) <= half
        assert hits_clustered / trials > 0.9
        assert hits_naive / trials < 0.82, "the data must be clustered enough to break the naive interval"

    def test_rejects_mismatched_labels(self):
        with pytest.raises(ValueError):
            clustered_mean_ci([1.0, 0.0, 1.0], ["a", "b"])


class TestPaired:
    def test_matches_scipy_paired_t(self):
        rng = np.random.default_rng(5)
        a = rng.random(40) < 0.6  # bool arrays, as an eval log stores correctness
        b = rng.random(40) < 0.7
        expected = stats.ttest_rel(b.astype(float), a.astype(float)).confidence_interval(0.95)

        mean, low, high = paired_difference(a, b)
        assert mean == pytest.approx(b.mean() - a.mean())
        assert (low, high) == pytest.approx((expected.low, expected.high), rel=1e-10)

    def test_pairing_narrows_the_interval_for_correlated_models(self):
        rng = np.random.default_rng(6)
        difficulty = rng.normal(0, 3, 1000)
        a = (rng.random(1000) < 1 / (1 + np.exp(-(0.8 + difficulty)))).astype(float)
        b = (rng.random(1000) < 1 / (1 + np.exp(-(1.0 + difficulty)))).astype(float)
        _, low, high = paired_difference(a, b)
        unpaired_half = 1.959963984540054 * np.sqrt(a.var(ddof=1) / 1000 + b.var(ddof=1) / 1000)
        assert (high - low) / 2 < 0.8 * unpaired_half

    def test_rejects_unpaired_input(self):
        with pytest.raises(ValueError):
            paired_difference([1, 0, 1], [1, 0])


class TestBootstrap:
    def test_follows_the_specified_resampling(self):
        x = np.random.default_rng(8).lognormal(0, 1, 30)
        rng = np.random.default_rng(11)
        replicates = np.median(x[rng.integers(0, 30, size=(2000, 30))], axis=1)
        expected = np.quantile(replicates, [0.05, 0.95])
        estimate, low, high = bootstrap_ci(x, np.median, n_boot=2000, level=0.9, seed=11)
        assert estimate == pytest.approx(np.median(x))
        assert (low, high) == pytest.approx(tuple(expected), rel=1e-12)

    def test_follows_the_specified_resampling_for_a_continuous_statistic(self):
        # mean replicates have no ties, so the quantile method and the estimate are both pinned down
        x = np.random.default_rng(12).lognormal(0, 1, 30)
        rng = np.random.default_rng(5)
        replicates = np.mean(x[rng.integers(0, 30, size=(1500, 30))], axis=1)
        expected = np.quantile(replicates, [0.025, 0.975])
        estimate, low, high = bootstrap_ci(x, np.mean, n_boot=1500, level=0.95, seed=5)
        assert estimate == pytest.approx(x.mean(), rel=1e-12), "the statistic of the sample, not of the replicates"
        assert (low, high) == pytest.approx(tuple(expected), rel=1e-12)

    def test_calls_the_statistic_on_whole_matrices(self):
        calls = []

        def spy(sample, axis):
            calls.append(np.shape(sample))
            return np.mean(sample, axis=axis)

        bootstrap_ci(np.arange(25.0), spy, n_boot=500)
        assert (500, 25) in calls, "one vectorized call over all resamples, not one call per resample"
        assert len(calls) <= 2

    def test_seed_makes_it_reproducible(self):
        x = np.random.default_rng(9).random(40)
        assert bootstrap_ci(x, np.mean, 1000, seed=3) == bootstrap_ci(x, np.mean, 1000, seed=3)
        assert bootstrap_ci(x, np.mean, 1000, seed=3) != bootstrap_ci(x, np.mean, 1000, seed=4)

    def test_interval_contains_the_mean_of_a_large_sample(self):
        x = np.random.default_rng(10).exponential(1.0, 2000)
        _, low, high = bootstrap_ci(x, np.mean, n_boot=4000)
        assert low < 1.0 < high and high - low < 0.15

    @pytest.mark.parametrize(
        ("values", "n_boot", "level"), [([1.0], 100, 0.95), ([1.0, 2.0], 0, 0.95), ([1.0, 2.0], 10, 1.5)]
    )
    def test_rejects_bad_input(self, values, n_boot, level):
        with pytest.raises(ValueError):
            bootstrap_ci(values, np.mean, n_boot=n_boot, level=level)
