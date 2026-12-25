from __future__ import annotations

import copy

import numpy as np
import pytest
from preemption import (
    BlockScheduler,
    Limits,
    Request,
    blocks_for,
    cheaper_recovery,
    simulate,
)


def req(request_id, prompt, output, maximum=None, arrival=0.0):
    return Request(request_id, arrival, prompt, output, output if maximum is None else maximum)


def scheduler_of(requests, total_blocks, block_size=4, max_running=8, watermark=0, **policy):
    scheduler = BlockScheduler(Limits(total_blocks, block_size, max_running, watermark), **policy)
    for request in requests:
        scheduler.submit(request)
    return scheduler


def ids(states):
    return [state.request.request_id for state in states]


def turns(scheduler, max_steps=20_000):
    """Yields before every step until nothing is left; the cap turns a livelock into a failure."""
    for _ in range(max_steps):
        if not (scheduler.waiting or scheduler.running):
            return
        yield
    pytest.fail("the scheduler makes no progress")


def drain(scheduler):
    return [scheduler.step() for _ in turns(scheduler)]


def random_requests(seed, count=30):
    rng = np.random.default_rng(seed)
    rows = zip(rng.integers(1, 40, count), rng.integers(1, 40, count), rng.integers(0, 20, count), strict=True)
    return [req(i, int(p), int(t), int(t + extra)) for i, (p, t, extra) in enumerate(rows)]


POLICIES = pytest.mark.parametrize(
    "policy",
    [
        {"admission": "grow", "recovery": "recompute"},
        {"admission": "grow", "recovery": "swap"},
        {"admission": "reserve", "recovery": "recompute"},
        {"admission": "grow", "recovery": "recompute", "watermark": 3},
    ],
    ids=["recompute", "swap", "reserve", "watermark"],
)


class TestBlocksFor:
    @pytest.mark.parametrize(("tokens", "blocks"), [(0, 0), (1, 1), (15, 1), (16, 1), (17, 2), (32, 2), (33, 3)])
    def test_rounds_up(self, tokens, blocks):
        assert blocks_for(tokens, 16) == blocks

    def test_is_exact_for_large_numbers(self):
        assert blocks_for(10**17 + 1, 10) == 10**16 + 1

    @pytest.mark.parametrize(("tokens", "size"), [(-1, 4), (3, 0), (3, -2)])
    def test_rejects_invalid_input(self, tokens, size):
        with pytest.raises(ValueError):
            blocks_for(tokens, size)


class TestCheaperRecovery:
    def test_a_copy_is_paid_twice(self):
        assert cheaper_recovery(3.0, 1.0) == "swap"
        assert cheaper_recovery(3.0, 2.0) == "recompute"

    def test_a_tie_is_recompute(self):
        assert cheaper_recovery(2.0, 1.0) == "recompute"

    @pytest.mark.parametrize("costs", [(-1.0, 1.0), (1.0, -1.0), (float("nan"), 1.0), (1.0, float("inf"))])
    def test_rejects_invalid_costs(self, costs):
        with pytest.raises(ValueError):
            cheaper_recovery(*costs)


class TestSubmit:
    def test_the_last_token_needs_no_room(self):
        # 5 + 4 - 1 = 8 tokens fill two blocks of 4 exactly
        scheduler = scheduler_of([req(0, 5, 2, 4)], total_blocks=2)
        assert ids(scheduler.waiting) == [0]
        drain(scheduler)

    def test_rejects_what_can_never_fit(self):
        scheduler = scheduler_of([], total_blocks=2)
        with pytest.raises(ValueError):
            scheduler.submit(req(0, 5, 1, 5))
        assert not scheduler.waiting


class TestAdmission:
    def test_grow_takes_blocks_for_the_prompt_only(self):
        scheduler = scheduler_of([req(0, 5, 3, 20)], total_blocks=10)
        scheduler.step()
        assert scheduler.running[0].blocks == 2
        assert scheduler.free_blocks == 8

    def test_reserve_takes_the_worst_case_at_once(self):
        scheduler = scheduler_of([req(0, 5, 3, 20)], total_blocks=10, admission="reserve")
        scheduler.step()
        assert scheduler.running[0].blocks == 6
        assert scheduler.free_blocks == 4

    def test_stops_at_the_first_that_does_not_fit(self):
        scheduler = scheduler_of([req(0, 8, 2), req(1, 12, 2), req(2, 1, 2)], total_blocks=4)
        assert scheduler.step().admitted == (0,)
        assert ids(scheduler.waiting) == [1, 2]

    def test_respects_max_running(self):
        scheduler = scheduler_of([req(i, 1, 2) for i in range(5)], total_blocks=10, max_running=3)
        assert scheduler.step().admitted == (0, 1, 2)

    def test_watermark_counts_only_beside_running_requests(self):
        # the first takes 2 of 4 blocks although only 2 stay free; the second would leave 1 < 2
        scheduler = scheduler_of([req(0, 8, 2), req(1, 4, 2)], total_blocks=4, watermark=2)
        assert scheduler.step().admitted == (0,)

    def test_watermark_may_be_reached_exactly(self):
        scheduler = scheduler_of([req(0, 4, 2), req(1, 4, 2)], total_blocks=4, watermark=2)
        assert scheduler.step().admitted == (0, 1)

    def test_a_request_larger_than_the_rest_beside_the_watermark_still_runs(self):
        scheduler = scheduler_of([req(0, 16, 1)], total_blocks=4, watermark=3)
        assert scheduler.step().finished == (0,)


class TestStep:
    def test_prefill_then_decode(self):
        scheduler = scheduler_of([req(0, 6, 3)], total_blocks=10)
        steps = drain(scheduler)
        assert [step.weight_tokens for step in steps] == [6, 1, 1]
        assert [step.cached_tokens for step in steps] == [0, 6, 7]
        assert [step.finished for step in steps] == [(), (), (0,)]
        assert scheduler.free_blocks == 10

    def test_growth_is_paid_when_a_block_boundary_is_crossed(self):
        scheduler = scheduler_of([req(0, 3, 7)], total_blocks=10)
        used = []
        for _ in range(6):
            scheduler.step()
            used.append(10 - scheduler.free_blocks)
        assert used == [1, 1, 2, 2, 2, 2]

    def test_running_requests_are_served_before_new_ones(self):
        scheduler = scheduler_of([req(0, 4, 5)], total_blocks=3)
        scheduler.step()
        scheduler.submit(req(1, 8, 1))  # 2 blocks are free, but request 0 needs one of them now
        result = scheduler.step()
        assert result.admitted == () and result.delivered == (0,)

    def test_a_place_freed_by_a_finished_request_is_used_in_the_next_step(self):
        scheduler = scheduler_of([req(0, 4, 1), req(1, 4, 1)], total_blocks=1)
        assert [step.delivered for step in drain(scheduler)] == [(0,), (1,)]

    def test_requests_that_finish_together_are_reported_in_running_order(self):
        scheduler = scheduler_of([req(i, 4, 1) for i in (7, 2, 5)], total_blocks=3)
        assert scheduler.step().finished == (7, 2, 5)


class TestPreemption:
    def pressed(self, **policy):
        """Three requests of one full block each on three blocks: after the first step all need a second block."""
        scheduler = scheduler_of([req(i, 4, 4) for i in range(3)], total_blocks=3, **policy)
        scheduler.step()
        return scheduler

    def test_the_latest_request_goes_first(self):
        scheduler = self.pressed()
        result = scheduler.step()
        # 2 gives its block to 0; then 1 finds nothing left behind it and preempts itself
        assert result.preempted == (2, 1)
        assert result.delivered == (0,)
        assert ids(scheduler.waiting) == [1, 2]

    def test_victims_hold_nothing(self):
        scheduler = self.pressed()
        scheduler.step()
        assert all(state.blocks == state.cached == 0 for state in scheduler.waiting)
        assert scheduler.free_blocks == 1

    def test_a_step_that_preempts_admits_nobody(self):
        preempting = [s for seed in range(5) for s in drain(scheduler_of(random_requests(seed), 30)) if s.preempted]
        assert len(preempting) > 20
        assert all(step.admitted == () for step in preempting)

    def test_recompute_feeds_prompt_and_generated_tokens_again(self):
        scheduler = self.pressed()
        result = scheduler.step()
        assert (result.dropped_tokens, result.swapped_tokens) == (8, 0)
        resumed = next(step for step in drain(scheduler) if 1 in step.admitted)
        # 4 prompt tokens and 1 generated token go through the weights
        assert resumed.weight_tokens == 5 * len(resumed.admitted)

    def test_swap_brings_the_cache_back(self):
        scheduler = self.pressed(recovery="swap")
        result = scheduler.step()
        assert (result.dropped_tokens, result.swapped_tokens) == (0, 8)
        resumed = next(step for step in drain(scheduler) if 1 in step.admitted)
        assert resumed.swapped_tokens == 4 * len(resumed.admitted)
        assert resumed.weight_tokens == len(resumed.delivered)

    def test_generated_tokens_are_kept(self):
        scheduler = self.pressed()
        scheduler.step()
        assert [state.generated for state in scheduler.waiting] == [1, 1]
        delivered = [i for step in drain(scheduler) for i in step.delivered]
        assert [delivered.count(i) for i in range(3)] == [2, 3, 3]

    def test_reserve_never_preempts(self):
        scheduler = scheduler_of(random_requests(1), total_blocks=40, admission="reserve")
        assert all(step.preempted == () for step in drain(scheduler))

    def test_watermark_prevents_preemptions(self):
        def preemptions(watermark):
            total = 0
            for seed in range(5):
                scheduler = scheduler_of(random_requests(seed), total_blocks=40, max_running=30, watermark=watermark)
                total += sum(len(step.preempted) for step in drain(scheduler))
            return total

        assert preemptions(12) < 0.5 * preemptions(0)

    def test_the_policy_does_not_see_the_answer_length(self):
        def first_steps(output):
            scheduler = scheduler_of([req(i, 5, output, 30) for i in range(6)], total_blocks=12)
            return [scheduler.step() for _ in range(9)]

        assert first_steps(10) == first_steps(30)

    def test_order_follows_submission_not_the_ids(self):
        scheduler = scheduler_of([req(i, 4, 4) for i in (7, 2, 5)], total_blocks=3)
        assert scheduler.step().delivered == (7, 2, 5)
        result = scheduler.step()
        assert result.preempted == (5, 2) and result.delivered == (7,)
        assert ids(scheduler.waiting) == [2, 5]

    def test_a_swapped_cache_is_read_again_in_the_step_that_resumes(self):
        steps = drain(scheduler_of([req(0, 4, 4), req(1, 4, 4)], total_blocks=2, recovery="swap"))
        resumed = next(step for step in steps[1:] if step.admitted == (1,))
        assert (resumed.weight_tokens, resumed.cached_tokens, resumed.swapped_tokens) == (1, 4, 4)

    @pytest.mark.parametrize(("recovery", "swapped"), [("recompute", 0), ("swap", 4)])
    def test_preempt_last_returns_the_victim(self, recovery, swapped):
        scheduler = scheduler_of([req(0, 4, 4), req(1, 4, 4)], total_blocks=4, recovery=recovery)
        scheduler.step()
        victim = scheduler.preempt_last()
        assert victim is scheduler.waiting[0] and victim.request.request_id == 1
        assert (victim.blocks, victim.cached, victim.swapped, victim.generated) == (0, 0, swapped, 1)
        assert scheduler.free_blocks == 3


class TestInvariants:
    @POLICIES
    @pytest.mark.parametrize("seed", range(6))
    def test_blocks_are_conserved_and_suffice(self, policy, seed):
        scheduler = scheduler_of(random_requests(seed), total_blocks=30, **policy)
        for _ in turns(scheduler):
            scheduler.step()
            assert scheduler.free_blocks >= 0
            assert scheduler.free_blocks + sum(state.blocks for state in scheduler.running) == 30
            assert all(state.blocks == 0 for state in scheduler.waiting)
            assert all(state.blocks * 4 >= state.cached for state in scheduler.running)

    @POLICIES
    def test_every_request_gets_exactly_its_tokens(self, policy):
        requests = random_requests(7)
        steps = drain(scheduler_of(requests, total_blocks=30, **policy))
        delivered = [i for step in steps for i in step.delivered]
        assert all(delivered.count(r.request_id) == r.output_tokens for r in requests)

    @POLICIES
    def test_queue_and_batch_stay_in_submission_order(self, policy):
        scheduler = scheduler_of(random_requests(8), total_blocks=30, **policy)
        for _ in turns(scheduler):
            scheduler.step()
            order = ids(scheduler.running) + ids(scheduler.waiting)
            assert order == sorted(order)

    @POLICIES
    def test_the_oldest_request_advances_in_every_step(self, policy):
        scheduler = scheduler_of(random_requests(9), total_blocks=30, **policy)
        for _ in turns(scheduler):
            oldest = min(ids(scheduler.running) + ids(scheduler.waiting))
            assert oldest in scheduler.step().delivered

    def test_recomputed_work_is_what_was_dropped(self):
        requests = random_requests(10)
        steps = drain(scheduler_of(requests, total_blocks=30))
        dropped = sum(step.dropped_tokens for step in steps)
        assert dropped > 0
        needed = sum(r.prompt_tokens + r.output_tokens - 1 for r in requests)
        assert sum(step.weight_tokens for step in steps) == needed + dropped

    def test_swap_repeats_no_work_and_copies_both_ways(self):
        requests = random_requests(10)
        lost = sum(step.dropped_tokens for step in drain(scheduler_of(requests, total_blocks=30)))
        steps = drain(scheduler_of(requests, total_blocks=30, recovery="swap"))
        assert sum(step.weight_tokens for step in steps) == sum(r.prompt_tokens + r.output_tokens - 1 for r in requests)
        assert sum(step.swapped_tokens for step in steps) == 2 * lost


class TestSimulate:
    def test_a_preempted_request_shows_one_long_gap(self):
        requests = [req(i, 4, 4) for i in range(2)]
        outcome = simulate(BlockScheduler(Limits(2, 4, 8)), requests, lambda x, cached: 1.0)
        assert outcome.token_times_s[0] == (1, 2, 3, 4)
        assert outcome.token_times_s[1] == (1, 5, 6, 7)

    def test_input_is_not_changed(self):
        requests = random_requests(11)
        before = copy.deepcopy(requests)
        simulate(BlockScheduler(Limits(30, 4, 8)), requests, lambda x, cached: 1.0)
        assert requests == before
