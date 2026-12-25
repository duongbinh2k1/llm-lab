import copy
import math

import numpy as np
import pytest
from load_metrics import (
    Engine,
    Request,
    RequestMetrics,
    RequestTrace,
    Slo,
    goodput,
    max_rate,
    mean_count,
    meets_slo,
    poisson_arrivals,
    request_metrics,
    run_closed,
    run_open,
    summarize,
)


def trace(arrival, *times, prompt=10, admitted=None):
    return RequestTrace(arrival, arrival if admitted is None else admitted, prompt, tuple(times))


def metrics(ttft=0.5, tpot=0.05, e2e=2.0):
    return RequestMetrics(ttft, tpot, (), e2e)


def simple_engine(max_running=4, prefill=1.0, decode=0.25):
    """Prefill always takes `prefill` seconds and a decode step `decode` seconds, so times can be done by hand."""
    return Engine(lambda prompt_tokens: prefill, lambda cached: decode, max_running)


def sized_engine(max_running=4):
    """Costs that depend on the prompt, the batch and the cache, in exact binary fractions."""
    return Engine(lambda p: 0.5 + p / 64, lambda cached: 0.125 + len(cached) / 32 + sum(cached) / 1024, max_running)


def random_requests(count, seed, single=False):
    rng = np.random.default_rng(seed)
    low = 1 if single else 2
    return [
        Request(int(p), int(t)) for p, t in zip(rng.integers(1, 60, count), rng.integers(low, 12, count), strict=True)
    ]


def total_time(traces):
    return max(t.token_times_s[-1] for t in traces)


# ---------------------------------------------------------------- request_metrics


def test_metrics_by_hand():
    m = request_metrics(trace(1.0, 3.0, 3.5, 4.5, 5.0))
    assert m.ttft_s == pytest.approx(2.0)
    assert m.tpot_s == pytest.approx(2.0 / 3)
    assert m.itl_s == pytest.approx((0.5, 1.0, 0.5))
    assert m.e2e_s == pytest.approx(4.0)


def test_ttft_counts_the_queue():
    m = request_metrics(trace(1.0, 6.0, 7.0, admitted=5.0))
    assert m.ttft_s == pytest.approx(5.0), "TTFT starts at the arrival, not when the engine admits the request"


def test_single_token_has_no_tpot_and_no_gap():
    m = request_metrics(trace(0.0, 2.0))
    assert m.tpot_s is None
    assert tuple(m.itl_s) == ()
    assert m.e2e_s == m.ttft_s == 2.0


def test_tokens_delivered_together_are_one_delivery():
    m = request_metrics(trace(0.0, 1.0, 2.0, 2.0, 2.0, 4.0))
    assert m.itl_s == pytest.approx((1.0, 2.0)), "ITL is a gap between deliveries"
    assert m.tpot_s == pytest.approx(3.0 / 4), "TPOT is per token, however the tokens were grouped"


def test_all_tokens_in_one_delivery():
    m = request_metrics(trace(0.0, 1.5, 1.5, 1.5))
    assert m.tpot_s == 0.0
    assert tuple(m.itl_s) == ()


def test_end_to_end_identity():
    rng = np.random.default_rng(0)
    for _ in range(20):
        times = 1.0 + np.cumsum(rng.uniform(0.01, 1, int(rng.integers(2, 30))))
        m = request_metrics(trace(0.7, *times.tolist()))
        assert m.e2e_s == pytest.approx(m.ttft_s + (len(times) - 1) * m.tpot_s)
        assert sum(m.itl_s) == pytest.approx(m.e2e_s - m.ttft_s)


def test_trace_without_tokens_is_an_error():
    with pytest.raises(ValueError):
        request_metrics(trace(0.0))


# ---------------------------------------------------------------- summarize


def test_percentiles_over_requests_and_over_gaps():
    rng = np.random.default_rng(1)
    traces = []
    for _ in range(40):
        start = float(rng.uniform(0, 5))
        times = start + np.cumsum(rng.exponential(0.3, int(rng.integers(2, 40))))
        traces.append(trace(start, *times.tolist()))
    for q in (0, 50, 95, 99, 100):
        got = summarize(traces, q)
        ttft = [t.token_times_s[0] - t.arrival_s for t in traces]
        tpot = [(t.token_times_s[-1] - t.token_times_s[0]) / (len(t.token_times_s) - 1) for t in traces]
        gaps = np.concatenate([np.diff(t.token_times_s) for t in traces])
        assert got.ttft_s == pytest.approx(np.percentile(ttft, q))
        assert got.tpot_s == pytest.approx(np.percentile(tpot, q))
        assert got.itl_s == pytest.approx(np.percentile(gaps, q)), "ITL percentiles are over the gaps of all requests"
        assert got.e2e_s == pytest.approx(np.percentile([t.token_times_s[-1] - t.arrival_s for t in traces], q))


def test_requests_without_tpot_are_left_out():
    got = summarize([trace(0.0, 1.0), trace(0.0, 1.0, 3.0)], 0)
    assert got.tpot_s == pytest.approx(2.0), "a one-token request must not enter as TPOT 0"


def test_no_gap_at_all():
    got = summarize([trace(0.0, 1.0), trace(0.0, 2.0)], 50)
    assert got.tpot_s is None
    assert got.itl_s is None
    assert got.ttft_s == pytest.approx(1.5), "linear interpolation between order statistics"


def test_a_stall_shows_in_itl_and_not_in_tpot():
    smooth = [trace(0.0, *np.arange(1.0, 3.0, 0.02).tolist()) for _ in range(5)]
    times = np.arange(1.0, 3.0, 0.02)
    times[50:] += 1.0
    traces = [*smooth, trace(0.0, *times.tolist())]
    got = summarize(traces, 100)
    assert got.itl_s == pytest.approx(1.02)
    assert got.tpot_s < 0.04


@pytest.mark.parametrize("q", [-1, 100.5])
def test_percentile_outside_range(q):
    with pytest.raises(ValueError):
        summarize([trace(0.0, 1.0)], q)


def test_summary_of_nothing():
    with pytest.raises(ValueError):
        summarize([], 50)


def test_a_request_with_tpot_zero_counts_in_the_percentile():
    got = summarize([trace(0.0, 1.0, 1.0, 1.0), trace(0.0, 1.0, 3.0)], 50)
    assert got.tpot_s == pytest.approx(1.0), "all tokens in one delivery is TPOT 0, not a missing TPOT"


# ---------------------------------------------------------------- mean_count


def test_mean_count_by_hand():
    assert mean_count([(0.0, 2.0), (1.0, 4.0)], 0.0, 4.0) == pytest.approx(5.0 / 4)


def test_mean_count_clips_to_the_window():
    intervals = [(-3.0, 1.0), (2.0, 9.0), (-1.0, 20.0), (5.0, 6.0), (-4.0, -2.0)]
    assert mean_count(intervals, 0.0, 4.0) == pytest.approx((1.0 + 2.0 + 4.0) / 4)


def test_mean_count_matches_direct_integration():
    rng = np.random.default_rng(2)
    begin = rng.uniform(0, 10, 30)
    intervals = [(float(b), float(b + d)) for b, d in zip(begin, rng.exponential(2, 30), strict=True)]
    edges = np.unique(np.concatenate([np.ravel(intervals), [1.0, 8.0]]))
    edges = edges[(edges >= 1.0) & (edges <= 8.0)]
    area = sum(
        (right - left) * sum(b <= left and right <= e for b, e in intervals)
        for left, right in zip(edges, edges[1:], strict=False)
    )
    assert mean_count(intervals, 1.0, 8.0) == pytest.approx(area / 7.0)


def test_mean_count_of_no_interval_is_zero():
    assert mean_count([], 0.0, 1.0) == 0


@pytest.mark.parametrize(
    ("intervals", "start", "end"), [([(0, 1)], 1.0, 1.0), ([(0, 1)], 2.0, 1.0), ([(3, 1)], 0.0, 4.0)]
)
def test_mean_count_errors(intervals, start, end):
    with pytest.raises(ValueError):
        mean_count(intervals, start, end)


def test_mean_count_accepts_an_interval_of_length_zero():
    assert mean_count([(1.0, 1.0), (0.0, 2.0)], 0.0, 4.0) == pytest.approx(0.5)


# ---------------------------------------------------------------- meets_slo and goodput


@pytest.mark.parametrize(
    ("slo", "expected"),
    [
        (Slo(), True),
        (Slo(ttft_s=0.5, tpot_s=0.05, e2e_s=2.0), True),
        (Slo(ttft_s=0.49), False),
        (Slo(tpot_s=0.049), False),
        (Slo(e2e_s=1.9), False),
        (Slo(ttft_s=9.0, tpot_s=0.01, e2e_s=9.0), False),
    ],
)
def test_every_limit_is_checked_and_inclusive(slo, expected):
    assert meets_slo(metrics(), slo) is expected


def test_request_without_tpot_meets_the_tpot_limit():
    assert meets_slo(metrics(tpot=None), Slo(tpot_s=0.001)) is True
    assert meets_slo(metrics(tpot=None), Slo(ttft_s=0.1, tpot_s=0.001)) is False


def test_goodput_counts_requests_that_meet_all_limits():
    traces = [
        trace(0.0, 1.0, 1.5, 2.0),  # meets both
        trace(0.0, 3.0, 3.5, 4.0),  # late first token
        trace(0.0, 1.0, 3.0, 5.0),  # slow tokens
        trace(0.0, 1.0),  # one token
    ]
    assert goodput(traces, Slo(ttft_s=2.0, tpot_s=1.0), 8.0) == pytest.approx(2 / 8)


def test_goodput_errors_and_empty():
    assert goodput([], Slo(), 2.0) == 0
    with pytest.raises(ValueError):
        goodput([], Slo(), 0.0)


def test_goodput_of_a_negative_duration_is_an_error():
    with pytest.raises(ValueError):
        goodput([trace(0.0, 1.0)], Slo(), -1.0)


# ---------------------------------------------------------------- poisson_arrivals


def test_poisson_follows_the_stated_draws():
    got = poisson_arrivals(4.0, 50, np.random.default_rng(3))
    np.testing.assert_allclose(got, np.cumsum(np.random.default_rng(3).exponential(0.25, 50)))


def test_poisson_rate_and_variation():
    gaps = np.diff(poisson_arrivals(5.0, 40_000, np.random.default_rng(4)))
    assert gaps.mean() == pytest.approx(0.2, rel=0.03)
    assert gaps.std() / gaps.mean() == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize(("rate", "count"), [(0.0, 5), (-1.0, 5), (1.0, 0)])
def test_poisson_errors(rate, count):
    with pytest.raises(ValueError):
        poisson_arrivals(rate, count, np.random.default_rng(0))


# ---------------------------------------------------------------- run_open


def test_open_load_by_hand():
    traces = run_open(simple_engine(), [Request(10, 3), Request(10, 2)], [2.0, 2.5])
    # clock jumps to 2; prefill of 0 until 3; prefill of 1 (it arrived during that step) until 4; two decode steps
    assert traces[0] == RequestTrace(2.0, 2.0, 10, (3.0, 4.25, 4.5))
    assert traces[1] == RequestTrace(2.5, 3.0, 10, (4.0, 4.25))


def test_open_load_arrival_at_a_step_boundary_is_seen():
    traces = run_open(simple_engine(), [Request(10, 5), Request(10, 2)], [0.0, 1.0])
    assert traces[1].admitted_s == 1.0, "a request that arrives exactly when a step ends is in the next step"


def test_open_load_goes_idle_between_requests():
    traces = run_open(simple_engine(), [Request(10, 2), Request(10, 1)], [0.0, 100.0])
    assert traces[0].token_times_s == (1.0, 1.25)
    assert traces[1] == RequestTrace(100.0, 100.0, 10, (101.0,))


def test_open_load_keeps_true_arrivals_and_order():
    requests = random_requests(60, 5, single=True)
    arrivals = np.random.default_rng(5).uniform(0, 20, 60)
    arrivals.sort()
    traces = run_open(sized_engine(), requests, arrivals)
    assert [t.arrival_s for t in traces] == arrivals.tolist()
    assert [t.prompt_tokens for t in traces] == [r.prompt_tokens for r in requests]
    assert [len(t.token_times_s) for t in traces] == [r.output_tokens for r in requests]
    assert all(t.arrival_s <= t.admitted_s < t.token_times_s[0] for t in traces)


def reference_open(requests, arrivals, prefill, decode, max_running):
    """Independent event loop written from the rules, without the Engine class."""
    now, waiting, running, nxt = 0.0, [], [], 0
    times = {i: [] for i in range(len(requests))}
    while nxt < len(requests) or waiting or running:
        if not waiting and not running and arrivals[nxt] > now:
            now = arrivals[nxt]
        while nxt < len(requests) and arrivals[nxt] <= now:
            waiting.append(nxt)
            nxt += 1
        if waiting and len(running) < max_running:
            i = waiting.pop(0)
            now += prefill(requests[i].prompt_tokens)
            running.append(i)
            times[i].append(now)
        else:
            now += decode(tuple(requests[i].prompt_tokens + len(times[i]) - 1 for i in running))
            for i in running:
                times[i].append(now)
        running = [i for i in running if len(times[i]) < requests[i].output_tokens]
    return times


@pytest.mark.parametrize("seed", range(4))
def test_open_load_matches_a_reference_loop(seed):
    rng = np.random.default_rng(seed)
    requests = random_requests(80, seed, single=True)
    arrivals = np.cumsum(rng.exponential(0.8, 80)).tolist()
    engine = sized_engine(3)
    expected = reference_open(requests, arrivals, engine.prefill_s, engine.decode_s, 3)
    traces = run_open(engine, requests, arrivals)
    for i, t in enumerate(traces):
        np.testing.assert_allclose(t.token_times_s, expected[i])


@pytest.mark.parametrize("arrivals", [[0.0], [1.0, 0.5], [-1.0, 0.0], [0.0, 1.0, 2.0]])
def test_open_load_errors(arrivals):
    with pytest.raises(ValueError):
        run_open(simple_engine(), [Request(1, 1), Request(1, 1)], arrivals)


def test_open_load_does_not_change_its_inputs():
    requests, arrivals = random_requests(10, 6), np.arange(10.0)
    before = copy.deepcopy(requests), arrivals.copy()
    run_open(sized_engine(), requests, arrivals)
    assert requests == before[0]
    np.testing.assert_array_equal(arrivals, before[1])


# ---------------------------------------------------------------- run_closed


def test_closed_load_by_hand():
    traces = run_closed(simple_engine(), [Request(10, 2), Request(10, 1), Request(10, 1)], users=1)
    assert traces[0] == RequestTrace(0.0, 0.0, 10, (1.0, 1.25))
    assert traces[1] == RequestTrace(1.25, 1.25, 10, (2.25,))
    assert traces[2] == RequestTrace(2.25, 2.25, 10, (3.25,))


def test_closed_load_keeps_the_number_of_users():
    requests = random_requests(120, 7, single=True)
    traces = run_closed(sized_engine(3), requests, users=7)
    ends = sorted(t.token_times_s[-1] for t in traces)
    assert [t.arrival_s for t in traces[:7]] == [0.0] * 7
    assert [t.arrival_s for t in traces[7:]] == ends[: len(requests) - 7], "one finish, one new request, at once"


def test_closed_load_two_requests_finish_in_one_step():
    traces = run_closed(simple_engine(), [Request(10, 2), Request(10, 3), Request(10, 1), Request(10, 1)], users=2)
    # prefills end at 1 and 2; decode at 2.25 finishes request 0; request 2 is prefilled until 3.25
    assert traces[2] == RequestTrace(2.25, 2.25, 10, (3.25,))
    assert traces[3].arrival_s == 3.25
    both = run_closed(simple_engine(), [Request(10, 3), Request(10, 3), Request(10, 1), Request(10, 1)], users=2)
    assert both[2].arrival_s == both[3].arrival_s == 2.5


def test_closed_load_with_more_users_than_requests():
    traces = run_closed(simple_engine(), [Request(10, 1), Request(10, 1)], users=50)
    assert [t.arrival_s for t in traces] == [0.0, 0.0]


def test_closed_load_needs_a_user():
    with pytest.raises(ValueError):
        run_closed(simple_engine(), [Request(1, 1)], users=0)


# ---------------------------------------------------------------- the two loads together


def test_little_law_is_exact_when_the_system_starts_and_ends_empty():
    requests = random_requests(200, 8, single=True)
    traces = run_open(sized_engine(), requests, poisson_arrivals(0.9, 200, np.random.default_rng(8)))
    duration = total_time(traces)
    rate = len(traces) / duration
    in_system = mean_count([(t.arrival_s, t.token_times_s[-1]) for t in traces], 0.0, duration)
    running = mean_count([(t.admitted_s, t.token_times_s[-1]) for t in traces], 0.0, duration)
    assert in_system == pytest.approx(rate * np.mean([request_metrics(t).e2e_s for t in traces]))
    assert running == pytest.approx(rate * np.mean([t.token_times_s[-1] - t.admitted_s for t in traces]))
    assert running <= 4 < in_system, "this load queues, so the two counts must differ"


def test_closed_load_hides_the_queue_that_open_load_shows():
    requests = [Request(20, 8)] * 300
    closed = run_closed(sized_engine(), requests, users=4)
    capacity = len(closed) / total_time(closed)
    overload = run_open(sized_engine(), requests, poisson_arrivals(1.3 * capacity, 300, np.random.default_rng(9)))
    assert summarize(overload, 99).ttft_s > 10 * summarize(closed, 99).ttft_s
    assert len(overload) / total_time(overload) == pytest.approx(capacity, rel=0.1)


# ---------------------------------------------------------------- max_rate


def test_max_rate_stops_at_the_first_failure():
    shares = {1.0: 1.0, 2.0: 0.95, 3.0: 0.8, 4.0: 0.99}
    tried = []

    def attainment(rate):
        tried.append(rate)
        return shares[rate]

    assert max_rate(attainment, [1.0, 2.0, 3.0, 4.0], 0.9) == 2.0
    assert tried == [1.0, 2.0, 3.0], "a lucky pass after a failure must not count"


def test_max_rate_boundaries():
    assert max_rate(lambda rate: 0.9, [1.0, 2.0], 0.9) == 2.0, "a share equal to the target passes"
    assert max_rate(lambda rate: 0.5, [1.0, 2.0], 0.9) is None


@pytest.mark.parametrize(
    ("rates", "target"), [([], 0.9), ([1.0, 1.0], 0.9), ([2.0, 1.0], 0.9), ([1.0], 0.0), ([1.0], 1.1)]
)
def test_max_rate_errors(rates, target):
    with pytest.raises(ValueError):
        max_rate(lambda rate: math.nan, rates, target)


def test_max_rate_accepts_a_target_of_one():
    assert max_rate(lambda rate: 1.0 if rate < 3 else 0.999, [1.0, 2.0, 3.0], 1.0) == 2.0
