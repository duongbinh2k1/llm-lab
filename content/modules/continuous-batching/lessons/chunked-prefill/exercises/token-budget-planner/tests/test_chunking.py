from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from chunking import (
    Chunk,
    EngineState,
    Progress,
    Request,
    StepPlan,
    apply_plan,
    cached_tokens_read,
    largest_budget,
    plan_step,
    simulate,
)

UNLIMITED = 10**9


def req(request_id, prompt, output=4, arrival=0.0):
    return Request(request_id, arrival, prompt, output)


def decoding(request_id, prompt=10, generated=1, output=50):
    return Progress(req(request_id, prompt, output), prompt, generated)


def begun(request_id, prompt, prefilled, output=4):
    return Progress(req(request_id, prompt, output), prefilled)


def unit(weight_tokens, cached_tokens):
    return 1.0


def linear(weight_tokens, cached_tokens):
    return 0.5 + 0.01 * weight_tokens + 0.0001 * cached_tokens


def random_requests(seed, count=25):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0, count))
    return [Request(i, float(arrivals[i]), int(rng.integers(1, 60)), int(rng.integers(1, 15))) for i in range(count)]


class TestPlanStep:
    def test_decode_first_then_begun_prompts_then_new_ones(self):
        state = EngineState((begun(3, 20, 15), decoding(1), decoding(2)), (req(4, 30), req(5, 5)))
        assert plan_step(state, 12, 8) == StepPlan((1, 2), (Chunk(3, 5), Chunk(4, 5)))

    def test_order_of_running_does_not_put_a_prompt_before_a_decode(self):
        state = EngineState((begun(0, 100, 10), decoding(1)))
        assert plan_step(state, 4, 4) == StepPlan((1,), (Chunk(0, 3),))

    def test_a_short_prompt_leaves_budget_to_the_next(self):
        state = EngineState((), (req(0, 3), req(1, 4), req(2, 50), req(3, 5)))
        assert plan_step(state, 10, 8).chunks == (Chunk(0, 3), Chunk(1, 4), Chunk(2, 3))

    def test_budget_used_up_exactly_gives_no_empty_chunk(self):
        state = EngineState((decoding(0),), (req(1, 7), req(2, 5)))
        assert plan_step(state, 8, 8).chunks == (Chunk(1, 7),)

    def test_decodes_may_use_the_whole_budget(self):
        state = EngineState(tuple(decoding(i) for i in range(4)), ())
        assert plan_step(state, 4, 4) == StepPlan((0, 1, 2, 3), ())

    def test_max_running_counts_requests_started_by_the_plan(self):
        state = EngineState((decoding(0),), (req(1, 2), req(2, 2), req(3, 2)))
        assert plan_step(state, 100, 3).chunks == (Chunk(1, 2), Chunk(2, 2))

    def test_a_full_engine_still_continues_begun_prompts(self):
        state = EngineState((decoding(0), begun(1, 9, 4)), (req(2, 2),))
        assert plan_step(state, 100, 2) == StepPlan((0,), (Chunk(1, 5),))

    def test_begun_prompts_keep_admission_order(self):
        state = EngineState((begun(7, 9, 4), begun(2, 9, 4)))
        assert plan_step(state, 8, 4).chunks == (Chunk(7, 5), Chunk(2, 3))

    def test_nothing_to_do(self):
        assert plan_step(EngineState(), 8, 4) == StepPlan((), ())

    @pytest.mark.parametrize(("budget", "max_running"), [(3, 4), (4, 0), (0, 0)])
    def test_rejects_a_budget_that_cannot_cover_the_decodes(self, budget, max_running):
        with pytest.raises(ValueError):
            plan_step(EngineState(), budget, max_running)

    def test_order_never_follows_ids_or_lengths(self):
        running = (begun(9, 30, 10), decoding(8), begun(4, 12, 10), decoding(3))
        state = EngineState(running, (req(7, 6), req(1, 2)))
        assert plan_step(state, 100, 8) == StepPlan((8, 3), (Chunk(9, 20), Chunk(4, 2), Chunk(7, 6), Chunk(1, 2)))

    def test_an_engine_above_max_running_starts_nobody(self):
        state = EngineState(tuple(decoding(i) for i in range(3)), (req(3, 2), req(4, 2), req(5, 2)))
        assert plan_step(state, 10, 1).chunks == ()


class TestCachedTokensRead:
    def test_counts_decodes_and_the_earlier_part_of_a_prompt(self):
        state = EngineState((decoding(0, prompt=10, generated=3), begun(1, 40, 16)), (req(2, 5),))
        plan = StepPlan((0,), (Chunk(1, 8), Chunk(2, 5)))
        assert cached_tokens_read(state, plan) == 12 + 16

    def test_a_request_left_out_of_the_step_costs_nothing(self):
        state = EngineState((decoding(0, prompt=10), begun(1, 40, 16)))
        assert cached_tokens_read(state, StepPlan((0,), ())) == 10


class TestApplyPlan:
    def test_a_chunk_in_the_middle_yields_no_token(self):
        state, receivers = apply_plan(EngineState((begun(0, 20, 5),)), StepPlan((), (Chunk(0, 10),)))
        assert receivers == ()
        assert state.running == (begun(0, 20, 15),)

    def test_the_chunk_that_completes_the_prompt_yields_the_first_token(self):
        state, receivers = apply_plan(EngineState((begun(0, 20, 5),)), StepPlan((), (Chunk(0, 15),)))
        assert receivers == (0,)
        assert state.running == (Progress(req(0, 20), 20, 1),)

    def test_a_decode_adds_one_token(self):
        state, receivers = apply_plan(EngineState((decoding(0, generated=2),)), StepPlan((0,), ()))
        assert receivers == (0,)
        assert state.running == (decoding(0, generated=3),)

    def test_started_requests_join_behind_the_running_ones(self):
        before = EngineState((decoding(5),), (req(2, 3), req(1, 9), req(0, 4)))
        state, receivers = apply_plan(before, StepPlan((5,), (Chunk(2, 3), Chunk(1, 6))))
        assert [progress.request.request_id for progress in state.running] == [5, 2, 1]
        assert state.waiting == (req(0, 4),)
        assert receivers == (5, 2)

    def test_finished_requests_leave(self):
        before = EngineState((decoding(0, generated=3, output=4), decoding(1)), (req(2, 3, output=1),))
        state, receivers = apply_plan(before, StepPlan((0, 1), (Chunk(2, 3),)))
        assert receivers == (0, 1, 2)
        assert [progress.request.request_id for progress in state.running] == [1]

    def test_a_request_without_a_share_stays_as_it_is(self):
        before = EngineState((begun(0, 20, 5), begun(1, 20, 5)))
        state, _ = apply_plan(before, StepPlan((), (Chunk(0, 4),)))
        assert state.running[1] == begun(1, 20, 5)

    def test_state_is_not_changed(self):
        before = EngineState((begun(0, 20, 5), decoding(1)), (req(2, 3),))
        saved = copy.deepcopy(before)
        apply_plan(before, StepPlan((1,), (Chunk(0, 5), Chunk(2, 3))))
        assert before == saved

    def test_receivers_follow_running_order_not_decodes_first(self):
        before = EngineState((begun(0, 20, 5), decoding(1)))
        _, receivers = apply_plan(before, StepPlan((1,), (Chunk(0, 15),)))
        assert receivers == (0, 1)


class TestSimulation:
    @pytest.mark.parametrize("budget", [6, 17, 64, UNLIMITED])
    def test_every_request_gets_its_tokens_and_no_work_is_repeated(self, budget):
        requests = random_requests(0)
        outcome = simulate(requests, budget, 6, linear)
        assert {i: len(t) for i, t in outcome.token_times_s.items()} == {
            r.request_id: r.output_tokens for r in requests
        }
        prompt_work = sum(chunk.tokens for plan in outcome.plans for chunk in plan.chunks)
        assert prompt_work == sum(r.prompt_tokens for r in requests)

    @pytest.mark.parametrize("budget", [6, 17, 64])
    def test_budget_and_places_are_respected(self, budget):
        for plan in simulate(random_requests(1), budget, 6, linear).plans:
            assert 0 < plan.weight_tokens <= budget
            assert len(plan.decode) <= 6

    def test_no_decode_is_ever_left_out(self):
        # after its first token a request receives one in every following step until it ends
        outcome = simulate(random_requests(2), 6, 6, linear)
        step_of = {end: index for index, end in enumerate(outcome.end_times_s)}
        for times in outcome.token_times_s.values():
            steps = [step_of[time] for time in times]
            assert steps == list(range(steps[0], steps[0] + len(steps)))

    def test_at_most_one_prompt_is_left_unfinished_by_a_step(self):
        requests = {r.request_id: r for r in random_requests(3)}
        done = dict.fromkeys(requests, 0)
        for plan in simulate(list(requests.values()), 17, 6, linear).plans:
            for chunk in plan.chunks:
                done[chunk.request_id] += chunk.tokens
            assert sum(0 < done[i] < requests[i].prompt_tokens for i in requests) <= 1

    def test_first_token_waits_for_all_chunks(self):
        outcome = simulate([req(0, 25, 2)], 10, 4, unit)
        assert outcome.token_times_s[0] == (3, 4)

    def test_an_unlimited_budget_prefills_whole_prompts(self):
        outcome = simulate([req(0, 500, 3), req(1, 900, 2)], UNLIMITED, 4, unit)
        assert outcome.token_times_s == {0: (1, 2, 3), 1: (1, 2)}

    def test_a_small_budget_shortens_the_longest_gap_of_the_others(self):
        requests = [req(0, 5, 80), req(1, 2000, 2, arrival=3.0)]

        def longest_gap(budget):
            return max(np.diff(simulate(requests, budget, 4, linear).token_times_s[0]))

        assert longest_gap(UNLIMITED) > 5 * longest_gap(100)


class TestLargestBudget:
    @pytest.mark.parametrize("slo", [0.51, 0.6, 0.7351, 1.0, 2.0])
    def test_agrees_with_trying_every_budget(self, slo):
        allowed = [c for c in range(4, 121) if linear(c, 300) <= slo]
        assert largest_budget(linear, 4, 300, slo, 120) == max(allowed, default=0)

    def test_handles_a_flat_part_and_a_jump(self):
        def stairs(weight_tokens, cached_tokens):
            return 1.0 if weight_tokens <= 37 else 2.0

        assert largest_budget(stairs, 1, 0, 1.0, 1000) == 37

    def test_the_target_may_be_met_exactly(self):
        assert largest_budget(lambda x, cached: float(x), 2, 0, 9.0, 100) == 9

    def test_never_exceeds_max_budget(self):
        assert largest_budget(unit, 3, 0, 5.0, 77) == 77

    def test_zero_when_decode_alone_is_too_slow(self):
        assert largest_budget(linear, 10, 0, 0.55, 100) == 0

    def test_cached_tokens_reach_the_cost(self):
        assert largest_budget(linear, 1, 5000, 1.2, 1000) < largest_budget(linear, 1, 0, 1.2, 1000)

    def test_uses_few_calls(self):
        calls = []
        largest_budget(lambda x, cached: calls.append(x) or x / 1000, 1, 0, 300.5, 2**20)
        assert len(calls) <= math.log2(2**20) + 3

    @pytest.mark.parametrize(("sequences", "maximum"), [(0, 10), (11, 10)])
    def test_rejects_invalid_ranges(self, sequences, maximum):
        with pytest.raises(ValueError):
            largest_budget(linear, sequences, 0, 1.0, maximum)

    def test_a_range_of_one_budget(self):
        assert largest_budget(unit, 5, 0, 1.0, 5) == 5

    def test_zero_when_the_cache_alone_makes_decode_too_slow(self):
        assert largest_budget(linear, 10, 5000, 0.7, 100) == 0
