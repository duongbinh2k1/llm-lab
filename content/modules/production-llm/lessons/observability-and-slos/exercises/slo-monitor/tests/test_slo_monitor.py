import copy
import math

import numpy as np
import pytest
from slo_monitor import (
    Events,
    Histogram,
    RequestRecord,
    Rule,
    Status,
    budget_left,
    burn_rate,
    classify,
    count_within,
    firing,
    increase,
    merge,
    observe,
    quantile,
)

BOUNDS = (0.25, 0.5, 1.0, 2.0)


def hist(*per_bucket, bounds=BOUNDS):
    """A histogram from the number of observations in each bucket, the last one being +Inf."""
    return Histogram(tuple(bounds), tuple(int(c) for c in np.cumsum(per_bucket)))


def ordered(values, q):
    """The order statistic of rank ceil(q * n): the smallest value with at least a share q at or below it."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


# ---------------------------------------------------------------- classify


@pytest.mark.parametrize(
    ("status", "ttft", "duration", "expected"),
    [
        (Status.OK, 0.4, 9.0, True),
        (Status.OK, 1.0, 9.0, True),
        (Status.OK, 1.1, 9.0, False),
        (Status.REJECTED, None, 0.01, False),
        (Status.REJECTED, 0.4, 0.5, False),
        (Status.FAILED, None, 0.2, False),
        (Status.FAILED, 0.3, 4.0, False),
        (Status.INVALID, None, 0.01, None),
        (Status.INVALID, None, 5.0, None),
        (Status.INVALID, 0.4, 5.0, None),
        (Status.CANCELLED, 0.4, 3.0, True),
        (Status.CANCELLED, 1.5, 3.0, False),
        (Status.CANCELLED, None, 0.6, None),
        (Status.CANCELLED, None, 1.0, None),
        (Status.CANCELLED, None, 30.0, False),
    ],
)
def test_classify(status, ttft, duration, expected):
    got = classify(RequestRecord(status, ttft, duration), 1.0)
    assert got is expected, f"{status.name}, first token {ttft}, duration {duration}: expected {expected}, got {got}"


def test_the_limit_is_an_argument():
    assert classify(RequestRecord(Status.OK, 1.5, 9.0), 2.0) is True
    assert classify(RequestRecord(Status.CANCELLED, None, 1.5), 2.0) is None
    assert classify(RequestRecord(Status.CANCELLED, None, 0.5), 0.2) is False


def test_an_answer_without_a_first_token_is_an_error():
    with pytest.raises(ValueError):
        classify(RequestRecord(Status.OK, None, 1.0), 1.0)


# ---------------------------------------------------------------- observe


def test_observe_by_hand():
    h = observe([0.1, 0.3, 0.4, 1.5, 7.0], BOUNDS)
    assert tuple(h.bounds) == BOUNDS
    assert tuple(h.cumulative) == (1, 3, 3, 4, 5)


def test_a_value_equal_to_a_bound_is_inside_its_bucket():
    assert tuple(observe([0.25, 0.5, 1.0, 2.0], BOUNDS).cumulative) == (1, 2, 3, 4, 4)


def test_observe_nothing():
    assert tuple(observe([], BOUNDS).cumulative) == (0, 0, 0, 0, 0)


def test_observe_counts_match_the_definition():
    values = np.random.default_rng(0).lognormal(-0.5, 1.0, 2000).tolist()
    h = observe(values, BOUNDS)
    assert tuple(h.cumulative) == (*(sum(v <= b for v in values) for b in BOUNDS), 2000)


# ---------------------------------------------------------------- increase


def test_increase_between_two_snapshots():
    got = increase([hist(5, 3, 0, 0, 1), hist(9, 4, 2, 0, 1)])
    assert tuple(got.cumulative) == (4, 5, 7, 7, 7)


def test_increase_ignores_what_happened_before_the_window():
    assert increase([hist(5, 3, 0, 0, 1), hist(5, 3, 0, 0, 1)]).total == 0


def test_increase_across_a_restart():
    got = increase([hist(10, 0, 0, 0, 0), hist(14, 0, 0, 0, 0), hist(1, 2, 0, 0, 0), hist(1, 5, 0, 0, 0)])
    assert tuple(got.cumulative) == (5, 10, 10, 10, 10), "4 before the restart, then everything counted after it"


def test_a_restart_resets_every_bucket():
    # Only the total falls: the first bucket is larger than before although it also started again from zero.
    got = increase([hist(2, 0, 0, 0, 8), hist(3, 2, 0, 0, 0)])
    assert tuple(got.cumulative) == (3, 5, 5, 5, 5), "after a restart every count of the new snapshot is new"


def test_a_restart_seen_only_in_a_lower_bucket():
    got = increase([hist(6, 0, 0, 0, 0), hist(1, 0, 0, 0, 8)])
    assert tuple(got.cumulative) == (1, 1, 1, 1, 9)


def test_a_restart_that_no_cumulative_count_shows():
    # Cumulative (5, 5, 5, 5, 9), then (5, 9, 9, 9, 9): only the last bucket itself fell, from 4 to 0.
    got = increase([hist(5, 0, 0, 0, 4), hist(5, 4, 0, 0, 0)])
    assert tuple(got.cumulative) == (5, 9, 9, 9, 9), "a bucket that lost observations means a restart"


def test_increase_matches_the_requests_of_a_simulated_server():
    rng = np.random.default_rng(1)
    seen, counted, snapshots = [], [], [hist(0, 0, 0, 0, 0)]
    for step in range(30):
        if step in (11, 23):
            counted = []
        new = rng.lognormal(-0.5, 1.0, int(rng.integers(1, 9)) if step not in (11, 23) else 1).tolist()
        seen += new
        counted = counted + new
        snapshots.append(observe(counted, BOUNDS))
    assert tuple(increase(snapshots).cumulative) == tuple(observe(seen, BOUNDS).cumulative)


@pytest.mark.parametrize("snapshots", [[], [hist(1, 1, 1, 1, 1)]])
def test_increase_needs_two_snapshots(snapshots):
    with pytest.raises(ValueError):
        increase(snapshots)


def test_increase_needs_equal_bounds():
    with pytest.raises(ValueError):
        increase([hist(1, 1, 0, 0, 0), hist(1, 1, 0, 0, 0, bounds=(0.25, 0.5, 1.0, 3.0))])


# ---------------------------------------------------------------- merge


def test_merge_equals_observing_everything_together():
    rng = np.random.default_rng(2)
    parts = [rng.lognormal(mean, 0.7, count).tolist() for mean, count in ((-1.5, 400), (0.0, 50), (0.8, 7))]
    got = merge([observe(p, BOUNDS) for p in parts])
    assert tuple(got.cumulative) == tuple(observe([x for part in parts for x in part], BOUNDS).cumulative)


def test_merge_one():
    assert merge([hist(1, 2, 3, 4, 5)]) == hist(1, 2, 3, 4, 5)


def test_merge_errors():
    with pytest.raises(ValueError):
        merge([])
    with pytest.raises(ValueError):
        merge([hist(1, 1, 0, 0, 0), hist(1, 1, 0, 0, 0, bounds=(0.25, 0.5, 1.0, 3.0))])


def test_the_average_of_quantiles_is_not_the_quantile_of_all():
    busy, slow = hist(960, 40, 0, 0, 0), hist(0, 0, 0, 10, 0)
    together = quantile(merge([busy, slow]), 0.99).value
    average = (quantile(busy, 0.99).value + quantile(slow, 0.99).value) / 2
    assert together < 0.5
    assert average > 1.0


# ---------------------------------------------------------------- quantile


def test_quantile_interpolates_inside_the_bucket():
    got = quantile(hist(50, 30, 16, 4, 0), 0.75)  # rank 75: 25 of the 30 in (0.25, 0.5]
    assert got.value == pytest.approx(0.25 + 0.25 * 25 / 30)
    assert (got.lower, got.upper) == (0.25, 0.5)


def test_the_first_bucket_starts_at_zero():
    got = quantile(hist(8, 0, 0, 0, 0), 0.5)
    assert got.value == pytest.approx(0.125)
    assert (got.lower, got.upper) == (0.0, 0.25)


def test_a_rank_equal_to_a_cumulative_count_stays_in_that_bucket():
    got = quantile(hist(50, 50, 0, 0, 0), 0.5)
    assert got.value == pytest.approx(0.25)
    assert got.upper == 0.25


def test_empty_buckets_are_skipped():
    got = quantile(hist(4, 0, 0, 4, 0), 0.75)
    assert (got.lower, got.upper) == (1.0, 2.0)
    assert got.value == pytest.approx(1.5)


def test_quantile_beyond_the_last_bound():
    got = quantile(hist(90, 0, 0, 0, 10), 0.95)
    assert (got.value, got.lower, got.upper) == (2.0, 2.0, math.inf)


def test_the_largest_quantile():
    assert quantile(hist(3, 1, 0, 0, 0), 1).value == pytest.approx(0.5)


def test_quantile_of_nothing():
    assert quantile(hist(0, 0, 0, 0, 0), 0.99) is None


@pytest.mark.parametrize("q", [0, -0.1, 1.01, 99])
def test_quantile_range(q):
    with pytest.raises(ValueError):
        quantile(hist(1, 1, 1, 1, 1), q)
    with pytest.raises(ValueError):
        quantile(hist(0, 0, 0, 0, 0), q)


def test_the_true_quantile_is_in_the_reported_bucket():
    rng = np.random.default_rng(3)
    for _ in range(40):
        values = rng.lognormal(rng.uniform(-2, 1), rng.uniform(0.1, 1.5), int(rng.integers(1, 300))).tolist()
        for q in (0.25, 0.5, 0.875, 1.0):
            got, true = quantile(observe(values, BOUNDS), q), ordered(values, q)
            assert got.lower < true <= got.upper
            assert got.lower <= got.value <= got.upper


def test_geometric_bounds_limit_the_relative_error():
    ratio = 1.25
    bounds = [0.01 * ratio**i for i in range(40)]
    values = np.random.default_rng(4).lognormal(-1.0, 0.8, 5000).tolist()
    for q in (0.5, 0.95, 0.99):
        estimate = quantile(observe(values, bounds), q).value
        assert 1 / ratio < estimate / ordered(values, q) < ratio


# ---------------------------------------------------------------- count_within


def test_count_within_is_exact_at_a_bound():
    values = [0.2, 0.5, 0.500001, 0.9, 3.0]
    assert count_within(observe(values, BOUNDS), 0.5) == 2
    assert count_within(observe(values, BOUNDS), 2.0) == 4


@pytest.mark.parametrize("limit", [0.75, 0.1, 5.0, math.inf])
def test_count_within_refuses_to_guess(limit):
    with pytest.raises(ValueError):
        count_within(hist(1, 1, 1, 1, 1), limit)


# ---------------------------------------------------------------- burn_rate, budget_left


def test_burn_rate_by_hand():
    assert burn_rate(1000, 1, 0.999) == pytest.approx(1.0)
    assert burn_rate(1000, 20, 0.99) == pytest.approx(2.0)
    assert burn_rate(50, 50, 0.999) == pytest.approx(1000.0)
    assert burn_rate(50, 0, 0.999) == 0.0


def test_burn_rate_without_events_is_unknown():
    assert burn_rate(0, 0, 0.999) is None


@pytest.mark.parametrize(
    ("total", "bad", "slo"),
    [(10, 1, 1.0), (10, 1, 0.0), (10, 1, 99.9), (10, 11, 0.9), (10, -1, 0.9), (0, 1, 0.9), (0, 0, 1.0)],
)
def test_burn_rate_errors(total, bad, slo):
    with pytest.raises(ValueError):
        burn_rate(total, bad, slo)


def test_budget_left_counts_events_not_minutes():
    events = [Events(9900, 0), Events(100, 50)]  # half of a quiet minute failed: 50 of 10 000 requests
    assert budget_left(events, 0.99) == pytest.approx(0.5)


def test_budget_left_can_be_negative_or_whole():
    assert budget_left([Events(100, 3)], 0.99) == pytest.approx(-2.0)
    assert budget_left([Events(100, 0), Events(0, 0)], 0.99) == pytest.approx(1.0)
    assert budget_left([Events(0, 0)], 0.99) is None
    assert budget_left([], 0.99) is None


# ---------------------------------------------------------------- firing


def steady(minutes, start, stop, bad, total=1000):
    return [Events(total, bad if start <= t < stop else 0) for t in range(minutes)]


def on_minutes(flags):
    return [t for t, on in enumerate(flags) if on]


def test_detection_and_reset_of_a_page():
    # 10 % errors, budget 0.1 %: the hour passes 14.4 x 0.1 % in the 9th bad minute; the 5 minutes clear last.
    flags = firing(steady(300, 100, 130, 100), Rule(60, 5, 14.4), 0.999)
    assert len(flags) == 300
    assert on_minutes(flags) == list(range(108, 134))


def test_the_short_window_makes_the_alert_stop():
    events = steady(300, 100, 130, 100)
    both, long_only = (on_minutes(firing(events, Rule(60, short, 14.4), 0.999)) for short in (5, 60))
    assert both[0] == long_only[0]
    assert (both[-1], long_only[-1]) == (133, 180)


def test_the_long_window_ignores_a_blip():
    assert not any(firing(steady(200, 100, 102, 300), Rule(60, 5, 14.4), 0.999))


def test_equal_to_the_threshold_does_not_fire():
    events = [Events(8, 4)] * 6  # half of the events are bad, a quarter may be: burn rate exactly 2
    assert firing(events, Rule(4, 2, 2.0), 0.75) == [False] * 6
    assert firing(events, Rule(4, 2, 1.75), 0.75) == [True] * 6


def test_a_window_weights_requests_not_minutes():
    events = [Events(1000, 0), Events(10, 10)]  # 10 of 1 010 requests, although one of two minutes is all bad
    assert firing(events, Rule(2, 1, 2.0), 0.99) == [False, False]


def test_silence_does_not_fire():
    events = [Events(10, 10), Events(0, 0), Events(0, 0), Events(0, 0)]
    assert firing(events, Rule(3, 1, 10.0), 0.99) == [True, False, False, False]
    assert firing([], Rule(3, 1, 10.0), 0.99) == []


def test_firing_matches_the_definition():
    rng = np.random.default_rng(5)
    for _ in range(25):
        totals = rng.integers(0, 40, 80)
        events = [Events(int(n), int(rng.binomial(n, rng.choice([0.0, 0.1, 0.6])))) for n in totals]
        long, short, burn = int(rng.integers(5, 30)), int(rng.integers(1, 6)), float(rng.uniform(0.5, 6.0))

        def above(t, width, events=events, burn=burn):
            window = events[max(0, t + 1 - width) : t + 1]
            total, bad = sum(e.total for e in window), sum(e.bad for e in window)
            return total > 0 and bad / total / (1 - 0.95) > burn

        expected = [above(t, long) and above(t, short) for t in range(80)]
        assert list(firing(events, Rule(long, short, burn), 0.95)) == expected


def test_long_windows_cost_no_more_work():
    class Counted(int):
        additions = 0

        def __add__(self, other):
            Counted.additions += 1
            return Counted(int(self) + int(other))

        __radd__ = __add__

    events = [Events(Counted(10), Counted(1)) for _ in range(3000)]
    assert all(firing(events, Rule(1000, 100, 1.0), 0.99))
    assert Counted.additions <= 30 * 3000, "keep running sums instead of adding up every window again"


def test_nothing_is_modified():
    events, snapshots, values = steady(20, 5, 9, 100), [hist(1, 0, 0, 0, 0), hist(2, 1, 0, 0, 0)], [3.0, 0.1, 0.7]
    before = copy.deepcopy((events, snapshots, values))
    firing(events, Rule(6, 2, 1.0), 0.99)
    budget_left(events, 0.99)
    increase(snapshots)
    merge(snapshots)
    observe(values, list(BOUNDS))
    assert (events, snapshots, values) == before
