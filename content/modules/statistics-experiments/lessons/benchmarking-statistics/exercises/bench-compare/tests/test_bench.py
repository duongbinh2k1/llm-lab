import numpy as np
import pytest
from bench import is_regression, measure, quantile_ci, speedup_ci
from scipy import stats


class FakeMachine:
    """A clock that only moves when a fake function runs; every call is logged."""

    def __init__(self, drift_per_call=0.0):
        self.now = 0.0
        self.calls = []
        self.clock_reads = 0
        self.drift_per_call = drift_per_call  # the machine gets slower as it heats up

    def clock(self):
        self.clock_reads += 1
        return self.now

    def function(self, name, cost):
        def run():
            self.calls.append(name)
            self.now += cost * (1 + self.drift_per_call * len(self.calls))

        return run


class TestMeasure:
    def test_records_exact_durations_and_skips_warmup(self):
        machine = FakeMachine()
        fns = {"a": machine.function("a", 2.0), "b": machine.function("b", 5.0)}
        got = measure(fns, rounds=4, warmup=3, clock=machine.clock)
        assert machine.calls[:6] == ["a", "b"] * 3, "warmup calls every function, untimed, in order"
        assert set(got) == {"a", "b"}
        assert got["a"].tolist() == [2.0] * 4 and got["b"].tolist() == [5.0] * 4
        assert machine.clock_reads == 2 * 2 * 4, "two clock reads per timed call, none during warmup"

    def test_every_round_calls_each_function_once_in_a_shuffled_order(self):
        machine = FakeMachine()
        fns = {name: machine.function(name, 1.0) for name in "abcd"}
        measure(fns, rounds=30, warmup=0, seed=5, clock=machine.clock)
        rounds = [machine.calls[i : i + 4] for i in range(0, 120, 4)]
        assert all(sorted(r) == list("abcd") for r in rounds)
        assert len({tuple(r) for r in rounds}) > 10, "a fresh random order each round"

    def test_order_follows_the_seeded_permutations(self):
        machine = FakeMachine()
        fns = {name: machine.function(name, 1.0) for name in ("x", "y", "z")}
        measure(fns, rounds=5, warmup=0, seed=9, clock=machine.clock)
        rng = np.random.default_rng(9)
        expected = [["x", "y", "z"][i] for _ in range(5) for i in rng.permutation(3)]
        assert machine.calls == expected

    def test_interleaving_cancels_slow_drift(self):
        machine = FakeMachine(drift_per_call=0.002)
        fns = {"old": machine.function("old", 1.0), "new": machine.function("new", 1.0)}
        got = measure(fns, rounds=200, warmup=2, clock=machine.clock)
        assert np.median(got["new"]) / np.median(got["old"]) == pytest.approx(1.0, abs=0.01)

        blocked = FakeMachine(drift_per_call=0.002)
        first = measure({"old": blocked.function("old", 1.0)}, rounds=200, warmup=2, clock=blocked.clock)
        second = measure({"new": blocked.function("new", 1.0)}, rounds=200, warmup=2, clock=blocked.clock)
        assert np.median(second["new"]) / np.median(first["old"]) > 1.3, "back-to-back blocks see the drift"

    def test_runs_with_the_real_clock(self):
        got = measure({"sum": lambda: sum(range(1000))}, rounds=5)
        assert got["sum"].shape == (5,) and (got["sum"] > 0).all()

    @pytest.mark.parametrize(
        ("fns", "rounds", "warmup"), [({}, 3, 1), ({"a": lambda: None}, 0, 1), ({"a": lambda: None}, 3, -1)]
    )
    def test_rejects_bad_input(self, fns, rounds, warmup):
        with pytest.raises(ValueError):
            measure(fns, rounds, warmup)


class TestQuantileCi:
    def test_uses_the_order_statistic_ranks(self):
        x = np.random.default_rng(1).lognormal(0, 0.5, 1000)
        estimate, low, high = quantile_ci(x, 0.99)
        s = np.sort(x)
        assert estimate == pytest.approx(np.quantile(x, 0.99))
        assert (low, high) == (s[982], s[996]), "ranks 983 and 997 out of 1000"

    def test_median_interval(self):
        x = np.random.default_rng(2).exponential(1.0, 101)
        _, low, high = quantile_ci(x, 0.5, level=0.9)
        s = np.sort(x)
        lo_rank = int(stats.binom.ppf(0.05, 101, 0.5))
        hi_rank = int(stats.binom.ppf(0.95, 101, 0.5)) + 1
        assert (low, high) == (s[lo_rank - 1], s[hi_rank - 1])

    @pytest.mark.parametrize(("n", "q"), [(300, 0.01), (300, 0.99), (5, 0.5)])
    def test_rejects_too_few_samples_at_either_end(self, n, q):
        x = np.random.default_rng(5).random(n) + 0.1
        with pytest.raises(ValueError):
            quantile_ci(x, q)

    def test_six_samples_give_the_range_for_the_median(self):
        # low rank is exactly 1 and high rank exactly n: valid, the interval is (min, max)
        x = np.array([0.4, 0.1, 0.6, 0.3, 0.2, 0.5])
        assert quantile_ci(x, 0.5) == (pytest.approx(0.35), 0.1, 0.6)

    def test_does_not_modify_its_input(self):
        x = np.array([3.0, 1.0, 2.0, 5.0, 4.0, 6.0])
        quantile_ci(x, 0.5)
        speedup_ci(x, x[::-1], n_boot=50)
        assert x.tolist() == [3.0, 1.0, 2.0, 5.0, 4.0, 6.0]

    def test_p99_needs_at_least_368_samples(self):
        x = np.random.default_rng(3).random(400) + 0.1
        quantile_ci(x[:368], 0.99)
        with pytest.raises(ValueError):
            quantile_ci(x[:367], 0.99)

    def test_covers_at_least_the_promised_level(self):
        rng = np.random.default_rng(4)
        truth = stats.lognorm.ppf(0.9, 0.8)
        hits = 0
        trials = 1000
        for _ in range(trials):
            _, low, high = quantile_ci(rng.lognormal(0, 0.8, 200), 0.9)
            hits += low <= truth <= high
        assert hits / trials >= 0.94

    @pytest.mark.parametrize(
        ("samples", "q", "level"),
        [
            ([1.0, 2.0], 0.0, 0.95),
            ([1.0, 2.0], 1.0, 0.95),
            ([1.0, 2.0], 0.5, 1.0),
            ([1.0, 2.0], 0.5, 0.0),
            ([1.0, -2.0], 0.5, 0.9),
            ([1.0], 0.5, 0.9),
        ],
    )
    def test_rejects_bad_input(self, samples, q, level):
        with pytest.raises(ValueError):
            quantile_ci(samples, q, level)


def timings(rng, n, scale):
    return scale * rng.lognormal(0, 0.1, n)


class TestSpeedup:
    def test_follows_the_specified_resampling(self):
        rng = np.random.default_rng(5)
        base, cand = timings(rng, 40, 1.2), timings(rng, 30, 1.0)
        boot = np.random.default_rng(3)
        b = np.median(base[boot.integers(0, 40, size=(2000, 40))], axis=1)
        c = np.median(cand[boot.integers(0, 30, size=(2000, 30))], axis=1)
        expected = np.quantile(b / c, [0.05, 0.95])
        ratio, low, high = speedup_ci(base, cand, n_boot=2000, level=0.9, seed=3)
        assert ratio == pytest.approx(np.median(base) / np.median(cand))
        assert (low, high) == pytest.approx(tuple(expected), rel=1e-12)

    def test_a_faster_candidate_has_ratio_above_one(self):
        rng = np.random.default_rng(6)
        ratio, low, high = speedup_ci(timings(rng, 200, 1.25), timings(rng, 200, 1.0))
        assert 1 < low < ratio < high
        assert low < 1.25 < high

    def test_same_code_gives_an_interval_around_one(self):
        rng = np.random.default_rng(7)
        _, low, high = speedup_ci(timings(rng, 100, 1.0), timings(rng, 100, 1.0))
        assert low < 1 < high

    @pytest.mark.parametrize(
        ("base", "cand"), [([1.0, 0.0], [1.0, 1.0]), ([1.0, 2.0], [1.0]), ([1.0, np.inf], [1.0, 2.0])]
    )
    def test_rejects_bad_input(self, base, cand):
        with pytest.raises(ValueError):
            speedup_ci(base, cand)

    @pytest.mark.parametrize(("n_boot", "level"), [(0, 0.95), (100, 0.0), (100, 1.0), (100, 1.5)])
    def test_rejects_bad_settings(self, n_boot, level):
        with pytest.raises(ValueError):
            speedup_ci([1.0, 1.1, 1.2], [1.0, 1.1, 1.3], n_boot=n_boot, level=level)


class TestRegression:
    def test_flags_a_clear_slowdown(self):
        rng = np.random.default_rng(8)
        assert is_regression(timings(rng, 200, 1.0), timings(rng, 200, 1.10), threshold=0.05)

    def test_ignores_a_slowdown_below_the_threshold(self):
        rng = np.random.default_rng(9)
        assert not is_regression(timings(rng, 400, 1.0), timings(rng, 400, 1.02), threshold=0.05)

    def test_ignores_noise_and_speedups(self):
        rng = np.random.default_rng(10)
        assert not is_regression(timings(rng, 200, 1.0), timings(rng, 200, 1.0))
        assert not is_regression(timings(rng, 200, 1.0), timings(rng, 200, 0.8))

    def test_needs_confidence_not_just_a_slower_median(self):
        rng = np.random.default_rng(11)
        base = 1.0 * rng.lognormal(0, 0.6, 8)
        cand = 1.12 * rng.lognormal(0, 0.6, 8)
        assert np.median(cand) / np.median(base) > 1.05, "the point estimate alone looks like a regression"
        assert not is_regression(base, cand), "8 noisy samples are not enough to claim it"

    def test_strict_threshold_check(self):
        rng = np.random.default_rng(12)
        base, cand = timings(rng, 300, 1.0), timings(rng, 300, 1.2)
        _, low, _ = speedup_ci(cand, base)
        assert is_regression(base, cand, threshold=low - 1 - 1e-9)
        assert not is_regression(base, cand, threshold=low - 1)

    @pytest.mark.parametrize(("n_boot", "level", "seed"), [(500, 0.8, 3), (700, 0.99, 3), (500, 0.8, 21)])
    def test_passes_its_settings_to_the_interval(self, n_boot, level, seed):
        rng = np.random.default_rng(13)
        base, cand = 1.0 * rng.lognormal(0, 0.3, 40), 1.5 * rng.lognormal(0, 0.3, 40)
        _, low, _ = speedup_ci(cand, base, n_boot=n_boot, level=level, seed=seed)
        settings = {"n_boot": n_boot, "level": level, "seed": seed}
        assert is_regression(base, cand, threshold=low - 1 - 1e-9, **settings)
        assert not is_regression(base, cand, threshold=low - 1, **settings)

    @pytest.mark.parametrize("scale", [1.06, 1.10])
    def test_default_threshold_is_five_percent(self, scale):
        rng = np.random.default_rng(14)
        base, cand = timings(rng, 300, 1.0), timings(rng, 300, scale)
        _, low, _ = speedup_ci(cand, base)
        assert 0.01 < low - 1 < 0.09 and abs(low - 1.05) > 0.005, "the test data must sit near the threshold"
        assert is_regression(base, cand) == (low > 1.05)

    def test_zero_threshold_is_allowed(self):
        rng = np.random.default_rng(15)
        assert is_regression(timings(rng, 200, 1.0), timings(rng, 200, 1.1), threshold=0.0)

    def test_rejects_a_negative_threshold(self):
        with pytest.raises(ValueError):
            is_regression([1.0, 1.1], [1.0, 1.1], threshold=-0.1)
