from __future__ import annotations

import random
from collections.abc import Callable

import pytest
from disagg import (
    Job,
    LinearCost,
    Link,
    Mixed,
    Request,
    Result,
    Slo,
    _Progress,
    attainment,
    max_rate,
    plan_prefill,
    run_engine,
    simulate_separate,
    simulate_shared,
    summarize,
    transfer_ends,
)


def unit_cost(prefill_tokens: int, running: int, cached_tokens: int) -> float:
    """Every step lasts one second."""
    return 1.0


def token_cost(prefill_tokens: int, running: int, cached_tokens: int) -> float:
    """One second per 100 prompt tokens, at least one second."""
    return max(1.0, prefill_tokens / 100)


class Recorder:
    """A step cost that remembers what each step was charged for."""

    def __init__(self) -> None:
        self.steps: list[tuple[int, int, int]] = []

    def __call__(self, prefill_tokens: int, running: int, cached_tokens: int) -> float:
        self.steps.append((prefill_tokens, running, cached_tokens))
        return 1.0


def progress(*to_prefill: int) -> list[_Progress]:
    return [_Progress(i, tokens, 0, 5) for i, tokens in enumerate(to_prefill)]


def planned(waiting: list[_Progress], running: int, budget: int, places: int) -> list[tuple[int, int]]:
    return [(job.index, tokens) for job, tokens in plan_prefill(waiting, running, budget, places)]


def assert_times(actual: list[list[float]], expected: list[list[float]]) -> None:
    assert [len(times) for times in actual] == [len(times) for times in expected]
    for got, want in zip(actual, expected, strict=True):
        assert list(got) == pytest.approx(want)


class TestPlanPrefill:
    def test_a_prompt_takes_only_what_the_running_sequences_leave(self) -> None:
        assert planned(progress(1000), 12, 512, 64) == [(0, 500)]

    def test_what_is_left_goes_to_the_next_prompt(self) -> None:
        assert planned(progress(100, 300, 700), 0, 512, 64) == [(0, 100), (1, 300), (2, 112)]

    def test_no_budget_left_means_no_prompt(self) -> None:
        assert planned(progress(100), 64, 64, 128) == []

    def test_an_exact_fit_leaves_nothing_for_the_next_prompt(self) -> None:
        assert planned(progress(512, 10), 0, 512, 64) == [(0, 512)]

    def test_prompts_count_towards_max_running(self) -> None:
        assert planned(progress(10, 10, 10), 6, 512, 8) == [(0, 10), (1, 10)]

    def test_full_batch_admits_nobody(self) -> None:
        assert planned(progress(10), 8, 512, 8) == []

    def test_a_job_with_nothing_to_prefill_stops_the_plan(self) -> None:
        assert planned(progress(10, 0, 10), 0, 512, 8) == [(0, 10)]

    def test_nothing_is_changed(self) -> None:
        waiting = progress(100, 700)
        plan_prefill(waiting, 0, 512, 8)
        assert waiting == progress(100, 700)

    def test_empty_queue(self) -> None:
        assert planned([], 3, 512, 8) == []


class TestRunEngine:
    def test_one_job_gives_one_token_per_step(self) -> None:
        assert_times(run_engine([Job(0.0, 10, 0, 3)], unit_cost, 100, 4), [[1, 2, 3]])

    def test_a_long_prompt_is_cut_into_chunks(self) -> None:
        assert_times(run_engine([Job(0.0, 250, 0, 2)], unit_cost, 100, 4), [[3, 4]])

    def test_the_engine_waits_when_idle(self) -> None:
        jobs = [Job(2.5, 10, 0, 1), Job(9.0, 10, 0, 1)]
        assert_times(run_engine(jobs, unit_cost, 100, 4), [[3.5], [10.0]])

    def test_a_job_that_arrives_during_the_last_step_starts_after_it(self) -> None:
        jobs = [Job(0.0, 10, 0, 1), Job(0.5, 10, 0, 1)]
        assert_times(run_engine(jobs, unit_cost, 100, 4), [[1], [2]])

    def test_a_job_that_arrives_during_a_step_waits_for_its_end(self) -> None:
        jobs = [Job(0.0, 10, 0, 3), Job(0.5, 10, 0, 1)]
        assert_times(run_engine(jobs, unit_cost, 100, 4), [[1, 2, 3], [2]])

    def test_a_job_ready_exactly_at_a_step_boundary_joins_that_step(self) -> None:
        jobs = [Job(0.0, 10, 0, 3), Job(1.0, 10, 0, 1)]
        assert_times(run_engine(jobs, unit_cost, 100, 4), [[1, 2, 3], [2]])

    def test_a_whole_prompt_stalls_the_running_sequence(self) -> None:
        jobs = [Job(0.0, 100, 0, 4), Job(1.0, 800, 0, 1)]
        assert_times(run_engine(jobs, token_cost, 1000, 4), [[1, 9, 10, 11], [9]])

    def test_a_small_budget_spreads_the_stall(self) -> None:
        jobs = [Job(0.0, 100, 0, 4), Job(1.0, 800, 0, 1)]
        times = run_engine(jobs, token_cost, 201, 4)
        assert_times(times, [[1, 3, 5, 7], [9]])

    def test_max_running_makes_the_next_job_wait(self) -> None:
        jobs = [Job(0.0, 10, 0, 3), Job(0.0, 10, 0, 2)]
        assert_times(run_engine(jobs, unit_cost, 100, 1), [[1, 2, 3], [4, 5]])

    def test_cached_job_starts_without_a_prefill_step(self) -> None:
        assert_times(run_engine([Job(4.0, 0, 500, 2)], unit_cost, 8, 8), [[5, 6]])

    def test_cached_jobs_wait_for_a_place(self) -> None:
        jobs = [Job(0.0, 0, 5, 2), Job(0.0, 0, 5, 1), Job(0.0, 0, 5, 1)]
        assert_times(run_engine(jobs, unit_cost, 2, 2), [[1, 2], [1], [2]])

    def test_cost_sees_prompt_tokens_running_and_cached_tokens(self) -> None:
        cost = Recorder()
        run_engine([Job(0.0, 10, 0, 3), Job(1.0, 150, 0, 1)], cost, 100, 4)
        # Step 2: one sequence with 10 cached tokens, 99 tokens of an empty prompt. Step 3: 11 cached plus the 99.
        assert cost.steps == [(10, 0, 0), (99, 1, 10), (51, 1, 11 + 99)]

    def test_cached_tokens_of_a_transferred_job_grow_by_one(self) -> None:
        cost = Recorder()
        run_engine([Job(0.0, 0, 500, 3)], cost, 8, 8)
        assert cost.steps == [(0, 1, 500), (0, 1, 501), (0, 1, 502)]

    def test_budget_and_places_are_never_exceeded(self) -> None:
        rng = random.Random(4)
        jobs = [Job(float(i // 3), rng.randint(1, 90), 0, rng.randint(1, 9)) for i in range(80)]
        cost = Recorder()
        times = run_engine(jobs, cost, 40, 6)
        assert all(prefill + running <= 40 and running <= 6 for prefill, running, _ in cost.steps)
        assert sum(prefill for prefill, _, _ in cost.steps) == sum(job.to_prefill for job in jobs)
        assert [len(produced) for produced in times] == [job.to_generate for job in jobs]

    def test_first_tokens_come_in_order_of_arrival(self) -> None:
        rng = random.Random(5)
        jobs = [Job(float(i), rng.randint(1, 300), 0, 4) for i in range(40)]
        firsts = [times[0] for times in run_engine(jobs, unit_cost, 64, 8)]
        assert firsts == sorted(firsts)

    def test_no_jobs(self) -> None:
        assert run_engine([], unit_cost, 8, 8) == []

    @pytest.mark.parametrize(("budget", "places"), [(8, 0), (7, 8), (0, 0)])
    def test_rejects_a_budget_below_the_batch(self, budget: int, places: int) -> None:
        with pytest.raises(ValueError):
            run_engine([Job(0.0, 1, 0, 1)], unit_cost, budget, places)

    def test_jobs_are_not_changed(self) -> None:
        jobs = [Job(0.0, 50, 0, 2)]
        run_engine(jobs, unit_cost, 8, 8)
        assert jobs == [Job(0.0, 50, 0, 2)]


class TestSummarize:
    def test_three_metrics(self) -> None:
        result = summarize(Request(1.0, 10, 4), [3.0, 6.0, 7.0, 9.0])
        assert result == Result(pytest.approx(2.0), pytest.approx(2.0), pytest.approx(3.0))

    def test_one_token_has_no_tpot(self) -> None:
        assert summarize(Request(1.0, 10, 1), [3.0]) == Result(pytest.approx(2.0), None, None)

    @pytest.mark.parametrize("times", [[], [1.0], [1.0, 2.0, 3.0]])
    def test_rejects_a_wrong_number_of_tokens(self, times: list[float]) -> None:
        with pytest.raises(ValueError):
            summarize(Request(0.0, 10, 2), times)


class TestSimulateShared:
    def test_requests_are_dealt_in_turn(self) -> None:
        requests = [Request(0.0, 10, 1)] * 3
        results = simulate_shared(requests, unit_cost, 2, 10, 1)
        assert [r.ttft_s for r in results] == pytest.approx([1.0, 1.0, 2.0])

    def test_results_keep_the_order_of_the_requests(self) -> None:
        requests = [Request(0.0, 10, n) for n in (1, 2, 3, 4, 5)]
        results = simulate_shared(requests, unit_cost, 2, 100, 8)
        assert [r.tpot_s is None for r in results] == [True, False, False, False, False]
        assert [r.ttft_s for r in results] == pytest.approx([1.0] * 5)

    def test_more_engines_than_requests(self) -> None:
        assert len(simulate_shared([Request(0.0, 10, 1)], unit_cost, 4, 10, 1)) == 1

    def test_rejects_unsorted_requests_and_no_engine(self) -> None:
        with pytest.raises(ValueError):
            simulate_shared([Request(1.0, 1, 1), Request(0.0, 1, 1)], unit_cost, 1, 8, 8)
        with pytest.raises(ValueError):
            simulate_shared([Request(0.0, 1, 1)], unit_cost, 0, 8, 8)


class TestTransferEnds:
    LINK = Link(bandwidth=100.0, latency_s=0.5, kv_bytes_per_token=10.0)

    def test_idle_link(self) -> None:
        assert transfer_ends([1.0, 9.0], [10, 20], self.LINK) == pytest.approx([2.5, 11.5])

    def test_a_transfer_waits_for_the_one_before_it(self) -> None:
        assert transfer_ends([1.0, 1.0, 2.0], [10, 10, 10], self.LINK) == pytest.approx([2.5, 4.0, 5.5])

    def test_nothing_to_send(self) -> None:
        assert transfer_ends([], [], self.LINK) == []


class TestSimulateSeparate:
    LINK = Link(bandwidth=1000.0, latency_s=0.0, kv_bytes_per_token=10.0)

    def run(self, requests: list[Request], prefill: int = 1, decode: int = 1, places: int = 8) -> list[Result]:
        return simulate_separate(requests, token_cost, prefill, decode, self.LINK, 1000, places)

    def test_the_transfer_lands_in_the_first_gap_not_in_ttft(self) -> None:
        # Prefill 2 s, transfer 2 s, then one step per token.
        (result,) = self.run([Request(0.0, 200, 3)])
        assert result.ttft_s == pytest.approx(2.0)
        assert result.first_gap_s == pytest.approx(3.0)
        assert result.tpot_s == pytest.approx(2.0)

    def test_a_long_prompt_no_longer_stalls_the_others(self) -> None:
        requests = [Request(0.0, 100, 6), Request(1.0, 800, 2)]
        separate = self.run(requests)
        shared = simulate_shared(requests, token_cost, 1, 1000, 8)
        assert separate[0].tpot_s == pytest.approx(6 / 5)
        assert shared[0].tpot_s == pytest.approx(12 / 5)

    def test_one_token_requests_do_not_use_the_link(self) -> None:
        results = self.run([Request(0.0, 100, 1), Request(0.0, 100, 2)])
        # Both are prefilled in one step of 2 s; only the second cache (1 s) crosses the link.
        assert results[0] == Result(pytest.approx(2.0), None, None)
        assert results[1].first_gap_s == pytest.approx(2.0)

    def test_transfers_from_one_prefill_engine_queue(self) -> None:
        results = self.run([Request(0.0, 100, 2), Request(0.0, 100, 2)])
        assert [r.first_gap_s for r in results] == pytest.approx([2.0, 3.0])

    def test_each_prefill_engine_has_its_own_link(self) -> None:
        results = self.run([Request(0.0, 100, 2), Request(0.0, 100, 2)], prefill=2)
        assert [r.first_gap_s for r in results] == pytest.approx([2.0, 2.0])

    def test_decode_engines_are_dealt_in_order_of_arrival_of_the_cache(self) -> None:
        # The caches of requests 1 and 3 arrive first (at 2 s), then those of 0 and 2.
        requests = [Request(0.0, 400, 2), Request(0.0, 100, 9), Request(0.0, 400, 2), Request(0.0, 100, 9)]
        results = simulate_separate(requests, token_cost, 4, 2, self.LINK, 1000, 1)
        assert [r.ttft_s for r in results] == pytest.approx([4.0, 1.0, 4.0, 1.0])
        assert [r.first_gap_s for r in results] == pytest.approx([7.0, 2.0, 7.0, 2.0])

    def test_full_decode_engine_makes_the_cache_wait(self) -> None:
        results = simulate_separate([Request(0.0, 100, 4)] * 2, token_cost, 2, 1, self.LINK, 1000, 1)
        assert [r.first_gap_s for r in results] == pytest.approx([2.0, 5.0])

    def test_the_decode_engine_reads_the_whole_cache(self) -> None:
        cost = Recorder()
        simulate_separate([Request(0.0, 100, 3)], cost, 1, 1, self.LINK, 1000, 8)
        assert cost.steps == [(100, 0, 0), (0, 1, 100), (0, 1, 101)]

    def test_prefill_budget_cuts_prompts(self) -> None:
        (result,) = simulate_separate([Request(0.0, 100, 1)], unit_cost, 1, 1, self.LINK, 30, 8)
        assert result.ttft_s == pytest.approx(4.0)

    @pytest.mark.parametrize(("prefill", "decode"), [(0, 1), (1, 0)])
    def test_rejects_missing_engines(self, prefill: int, decode: int) -> None:
        with pytest.raises(ValueError):
            self.run([Request(0.0, 10, 2)], prefill, decode)

    def test_rejects_no_decode_engine_even_when_nothing_would_reach_it(self) -> None:
        with pytest.raises(ValueError):
            self.run([Request(0.0, 10, 1)], 1, 0)

    def test_the_latency_of_the_link_delays_the_second_token(self) -> None:
        near, far = (
            simulate_separate([Request(0.0, 100, 2)], token_cost, 1, 1, Link(1000.0, latency_s, 10.0), 1000, 8)[0]
            for latency_s in (0.0, 3.0)
        )
        assert far.ttft_s == pytest.approx(near.ttft_s), "P returns the first token before the transfer"
        assert far.tpot_s == pytest.approx(near.tpot_s + 3.0)

    def test_rejects_unsorted_requests(self) -> None:
        with pytest.raises(ValueError):
            self.run([Request(1.0, 10, 2), Request(0.0, 10, 2)])


class TestAttainment:
    SLO = Slo(1.0, 0.05)

    def test_both_limits_must_hold(self) -> None:
        results = [Result(0.5, 0.04, 0.1), Result(0.5, 0.06, 0.1), Result(1.5, 0.04, 0.1), Result(1.5, 0.06, 0.1)]
        assert attainment(results, self.SLO) == pytest.approx(0.25)

    def test_the_limit_itself_is_met(self) -> None:
        assert attainment([Result(1.0, 0.05, 0.1)], self.SLO) == 1.0

    def test_no_tpot_counts_as_met_but_ttft_still_counts(self) -> None:
        assert attainment([Result(0.5, None, None), Result(1.5, None, None)], self.SLO) == pytest.approx(0.5)

    def test_rejects_no_results(self) -> None:
        with pytest.raises(ValueError):
            attainment([], self.SLO)


class TestMaxRate:
    @staticmethod
    def table(shares: dict[float, float]) -> Callable[[float], float]:
        return lambda rate: shares[rate]

    def test_highest_rate_that_still_meets_the_target(self) -> None:
        assert max_rate(self.table({1: 1.0, 2: 0.9, 4: 0.5}), [1, 2, 4], 0.9) == 2

    def test_a_lucky_rate_after_a_failure_does_not_count(self) -> None:
        assert max_rate(self.table({1: 0.95, 2: 0.8, 4: 0.92}), [1, 2, 4], 0.9) == 1

    def test_stops_asking_after_the_first_failure(self) -> None:
        assert max_rate(self.table({1: 0.95, 2: 0.8}), [1, 2, 4], 0.9) == 1

    def test_none_and_all(self) -> None:
        assert max_rate(self.table({1: 0.1}), [1, 2], 0.9) is None
        assert max_rate(self.table({1: 0.9, 2: 0.9}), [1, 2], 0.9) == 2


class TestTheComparison:
    """The provided cost and the simulators together, on the simulated H100 of the lesson."""

    @staticmethod
    def cost(mixed: Mixed = Mixed.ONE_PASS) -> LinearCost:
        return LinearCost(0.002, 16e9, 16e9, 131_072, 0.7 * 989.5e12, 0.8 * 3.35e12, mixed)

    def test_the_verdict_depends_on_the_cost_of_a_mixed_step(self) -> None:
        requests = [Request(0.02 * i, 800, 200) for i in range(400)]
        link = Link(50e9, 10e-6, 131_072)
        slo = Slo(0.4, 0.010)
        separate = attainment(simulate_separate(requests, self.cost(), 1, 3, link, 16_384, 256), slo)
        shared = {mixed: attainment(simulate_shared(requests, self.cost(mixed), 4, 256, 256), slo) for mixed in Mixed}
        assert separate > 0.9
        assert shared[Mixed.ONE_PASS] > 0.9
        assert shared[Mixed.CHUNK_ON_TOP] < 0.5
        assert shared[Mixed.TWO_PASSES] < 0.5

    def test_sharing_carries_more_when_the_tpot_limit_is_loose(self) -> None:
        requests = [Request(0.0085 * i, 800, 200) for i in range(1500)]
        link = Link(50e9, 10e-6, 131_072)
        slo = Slo(0.4, 0.050)
        for mixed in Mixed:
            assert attainment(simulate_shared(requests, self.cost(mixed), 4, 2_048, 256), slo) > 0.9
        for prefill in (1, 2, 3):
            results = simulate_separate(requests, self.cost(), prefill, 4 - prefill, link, 16_384, 256)
            assert attainment(results, slo) < 0.9


class TestChargesAndLimits:
    def test_a_prompt_with_a_cached_prefix_is_charged_only_when_it_is_planned(self) -> None:
        cost = Recorder()
        times = run_engine([Job(0.0, 10, 100, 1), Job(0.0, 10, 50, 1)], cost, 10, 4)
        assert cost.steps == [(10, 0, 100), (10, 0, 50)], "the second prompt waits, so nobody reads its 50 tokens"
        assert_times(times, [[1], [2]])

    def test_max_running_does_not_limit_the_prefill_engines(self) -> None:
        link = Link(bandwidth=1000.0, latency_s=0.0, kv_bytes_per_token=10.0)
        results = simulate_separate([Request(0.0, 100, 1)] * 2, token_cost, 1, 1, link, 1000, 1)
        assert [r.ttft_s for r in results] == pytest.approx([2.0, 2.0]), "both prompts fit one step of 200 tokens"
