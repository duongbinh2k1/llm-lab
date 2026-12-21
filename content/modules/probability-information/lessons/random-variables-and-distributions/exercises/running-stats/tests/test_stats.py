import math

import numpy as np
import pytest
from stats import RunningStats, mean_confidence_interval


def test_update_matches_numpy():
    x = np.random.default_rng(0).normal(3.0, 2.0, size=1000)
    stats = RunningStats().update(x)
    assert stats.count == 1000
    assert stats.mean == pytest.approx(x.mean(), rel=1e-12)
    assert stats.variance() == pytest.approx(x.var(), rel=1e-10)
    assert stats.variance(ddof=1) == pytest.approx(x.var(ddof=1), rel=1e-10)


def test_streaming_in_chunks_equals_one_pass():
    x = np.random.default_rng(1).exponential(size=10_000)
    stats = RunningStats()
    for chunk in np.array_split(x, 37):
        stats = stats.update(chunk)
    assert stats.count == x.size
    assert stats.mean == pytest.approx(x.mean(), rel=1e-12)
    assert stats.variance() == pytest.approx(x.var(), rel=1e-10)


def test_one_value_at_a_time():
    stats = RunningStats()
    for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]:
        stats = stats.update(np.array([v]))
    assert (stats.count, stats.mean, stats.variance()) == (8, 5.0, pytest.approx(4.0))


def test_no_catastrophic_cancellation_far_from_zero():
    x = 1e9 + np.random.default_rng(2).normal(size=100_000)
    stats = RunningStats()
    for chunk in np.array_split(x, 10):
        stats = stats.update(chunk)
    assert stats.variance() == pytest.approx(x.var(), rel=1e-6), (
        "E[x²] − E[x]² loses every digit at 1e9 (it gives hundreds, not ~1): accumulate squared deviations instead"
    )


def test_float32_input_is_accumulated_in_float64():
    x = (1e6 + np.random.default_rng(3).normal(size=50_000)).astype(np.float32)
    stats = RunningStats().update(x)
    assert stats.variance() == pytest.approx(x.var(dtype=np.float64), rel=1e-6)


def test_merge_equals_seeing_everything():
    rng = np.random.default_rng(4)
    a, b = rng.normal(0.0, 1.0, 300), rng.normal(10.0, 3.0, 700)
    merged = RunningStats().update(a).merge(RunningStats().update(b))
    both = np.concatenate([a, b])
    assert merged.count == 1000
    assert merged.mean == pytest.approx(both.mean(), rel=1e-12)
    assert merged.variance() == pytest.approx(both.var(), rel=1e-10), (
        "the spread between the two means adds to m2: delta² · n_a · n_b / n"
    )
    reverse = RunningStats().update(b).merge(RunningStats().update(a))
    assert reverse.mean == pytest.approx(merged.mean) and reverse.m2 == pytest.approx(merged.m2)


def test_merge_with_empty_and_empty_updates():
    s = RunningStats().update(np.array([1.0, 3.0]))
    assert s.merge(RunningStats()) == s and RunningStats().merge(s) == s
    assert s.update(np.array([])) == s


def test_stats_are_immutable():
    s = RunningStats()
    t = s.update(np.array([1.0, 2.0]))
    assert s == RunningStats() and t.count == 2, "update returns a new RunningStats and leaves the old one alone"
    with pytest.raises(AttributeError):
        t.count = 5


def test_update_accepts_any_shape():
    x = np.arange(12.0).reshape(3, 4)
    stats = RunningStats().update(x)
    assert stats.count == 12 and stats.mean == pytest.approx(5.5)


def test_variance_needs_enough_values():
    with pytest.raises(ValueError):
        RunningStats().variance()
    with pytest.raises(ValueError):
        RunningStats().update(np.array([1.0])).variance(ddof=1)
    three = RunningStats().update(np.array([1.0, 2.0, 6.0]))
    assert three.variance(ddof=2) == pytest.approx(14.0)
    with pytest.raises(ValueError):
        three.variance(ddof=3)
    with pytest.raises(ValueError):
        three.variance(ddof=-1)


def test_confidence_interval_by_hand():
    low, high = mean_confidence_interval(np.array([1.0, 2.0, 3.0, 4.0]))
    half = 1.96 * math.sqrt((5 / 3) / 4)  # sample variance 5/3, n = 4
    assert (low, high) == (pytest.approx(2.5 - half), pytest.approx(2.5 + half))
    low99, high99 = mean_confidence_interval(np.array([1.0, 2.0, 3.0, 4.0]), z=2.576)
    assert 2.5 - low99 == pytest.approx(half * 2.576 / 1.96)
    assert high99 - 2.5 == pytest.approx(half * 2.576 / 1.96), "the half-width is z · s / √n"


def test_confidence_interval_covers_the_true_mean_about_95_percent_of_the_time():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(2000):
        low, high = mean_confidence_interval(rng.exponential(2.0, size=200))
        hits += low <= 2.0 <= high
    assert 0.92 <= hits / 2000 <= 0.97, f"coverage {hits / 2000:.3f}: the half-width is z · s / √n"


def test_confidence_interval_needs_two_values():
    with pytest.raises(ValueError):
        mean_confidence_interval(np.array([1.0]))
