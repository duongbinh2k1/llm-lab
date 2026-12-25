from __future__ import annotations

import copy
import itertools
import math

import numpy as np
import pytest
from fairness import (
    FirstComeFirstServed,
    Request,
    VirtualTokenCounter,
    first_that_fits,
    largest_service_gap,
    next_by_deadline,
    route,
    serve,
)


def req(request_id, tenant="a", prompt=10, output=5, arrival=0.0, slo=math.inf):
    return Request(request_id, tenant, arrival, prompt, output, slo)


def unit(weight_tokens, cached_tokens):
    return 1.0


def vtc(*requests, input_weight=1.0, output_weight=2.0):
    policy = VirtualTokenCounter(input_weight, output_weight)
    for request in requests:
        policy.on_arrival(request)
    return policy


def admit_next(policy):
    request = policy.next_request()
    policy.on_admit(request)
    return request.request_id


class TestCounters:
    def test_prompt_is_charged_at_admission_and_output_as_it_comes(self):
        policy = vtc(req(0, prompt=10), req(1), input_weight=3.0, output_weight=5.0)
        assert policy.counters["a"] == 0
        admit_next(policy)
        assert policy.counters["a"] == 30
        policy.on_output("a", 4)
        assert policy.counters["a"] == 50

    def test_output_is_charged_when_nothing_waits_any_more(self):
        policy = vtc(req(0))
        admit_next(policy)
        policy.on_output("a", 1)
        assert policy.counters["a"] == 12

    def test_smallest_counter_goes_next(self):
        policy = vtc(req(0, "a", 30), req(1, "a", 30), req(2, "b", 10), req(3, "b", 10), req(4, "b", 10))
        # a: 0 -> 30; b: 0 -> 10 -> 20 -> 30; then a, tied at 30, holds the older request
        assert [admit_next(policy) for _ in range(5)] == [0, 2, 3, 4, 1]

    def test_ties_go_to_the_earlier_then_the_smaller_id(self):
        policy = vtc(req(5, "a", arrival=1.0), req(9, "b", arrival=0.5), req(3, "c", arrival=1.0))
        assert [admit_next(policy) for _ in range(3)] == [9, 3, 5]

    def test_a_tenant_is_served_in_its_own_arrival_order(self):
        policy = vtc(req(4, arrival=0.0), req(2, arrival=1.0), req(3, arrival=2.0))
        assert [admit_next(policy) for _ in range(3)] == [4, 2, 3]

    def test_one_tenant_alone_is_first_come_first_served(self):
        rng = np.random.default_rng(0)
        requests = [req(i, "a", int(rng.integers(1, 40)), int(rng.integers(1, 20)), float(i)) for i in range(40)]
        assert serve(requests, vtc(), 120, unit) == serve(requests, FirstComeFirstServed(), 120, unit)

    def test_next_request_changes_nothing(self):
        policy = vtc(req(0), req(1, "b"))
        assert policy.next_request() == policy.next_request() == req(0)
        assert policy.counters == {"a": 0, "b": 0}

    def test_empty_queue(self):
        assert vtc().next_request() is None

    def test_only_the_front_of_a_tenant_can_be_admitted(self):
        policy = vtc(req(0), req(1))
        with pytest.raises(ValueError):
            policy.on_admit(req(1))
        with pytest.raises(ValueError):
            policy.on_admit(req(7, "nobody"))
        assert policy.counters == {"a": 0} and policy.next_request() == req(0)


class TestLift:
    def test_a_new_tenant_starts_at_the_smallest_queued_counter(self):
        policy = vtc(req(0, "a", 50), req(1, "a", 1), req(2, "b", 20), req(3, "b", 1))
        admit_next(policy), admit_next(policy)
        assert policy.counters == {"a": 50, "b": 20}
        policy.on_arrival(req(4, "c"))
        assert policy.counters["c"] == 20

    def test_only_tenants_with_waiting_requests_count(self):
        policy = vtc(req(0, "a", 5), req(1, "b", 50), req(2, "b", 1))
        admit_next(policy), admit_next(policy)  # a has nothing waiting now
        policy.on_arrival(req(3, "c"))
        assert policy.counters["c"] == 50

    def test_a_counter_never_goes_down(self):
        policy = vtc(req(0, "a", 90), req(1, "b", 10), req(2, "b", 10))
        admit_next(policy), admit_next(policy)
        policy.on_arrival(req(3, "a"))
        assert policy.counters == {"a": 90, "b": 10}

    def test_a_tenant_that_still_waits_is_not_lifted(self):
        policy = vtc(req(0, "a", 5), req(1, "b", 40), req(2, "b", 40), req(3, "a", 5))
        admit_next(policy), admit_next(policy)
        policy.counters["a"] = 1.0
        policy.on_arrival(req(4, "a"))
        assert policy.counters["a"] == 1.0

    def test_after_an_idle_queue_the_last_tenant_to_leave_sets_the_level(self):
        policy = vtc(req(0, "a", 30), req(1, "b", 70))
        admit_next(policy), admit_next(policy)
        policy.on_output("b", 5)
        policy.on_arrival(req(2, "c"))
        assert policy.counters["c"] == 80
        assert policy.last_to_leave == "b"

    def test_time_without_demand_is_not_credit(self):
        policy = vtc(*[req(i, "a", 10) for i in range(100)])
        for _ in range(60):
            admit_next(policy)
        for i in range(100, 160):
            policy.on_arrival(req(i, "late", 10, arrival=1.0))
        order = [admit_next(policy) for _ in range(20)]
        assert sum(i >= 100 for i in order) == 10

    def test_a_returning_tenant_is_lifted_to_the_queued_ones(self):
        policy = vtc(req(0, "b", 5), *[req(i, "a", 10) for i in range(1, 12)])
        while policy.counters["a"] < 90:
            admit_next(policy)
        assert policy.counters["b"] == 5 and "b" not in policy.queues
        policy.on_arrival(req(20, "b"))
        assert policy.counters["b"] == 90

    def test_a_returning_tenant_is_lifted_after_an_idle_queue(self):
        policy = vtc(req(0, "a", 30), req(1, "b", 70))
        admit_next(policy), admit_next(policy)
        policy.on_arrival(req(2, "a"))
        assert policy.counters == {"a": 70, "b": 70}

    def test_after_an_idle_queue_a_higher_counter_stays_and_is_not_the_level(self):
        policy = vtc(req(0, "a", 90), req(1, "b", 10))
        admit_next(policy), admit_next(policy)  # b leaves last, with the smaller counter
        policy.on_arrival(req(2, "c"))
        assert policy.counters["c"] == 10
        admit_next(policy)
        policy.on_arrival(req(3, "a"))
        assert policy.counters["a"] == 90

    def test_the_last_tenant_to_leave_does_not_count_while_somebody_waits(self):
        policy = vtc(req(0, "a", 90), req(1, "b", 10), req(2, "b", 10))
        admit_next(policy), admit_next(policy)
        assert policy.last_to_leave == "a"
        policy.on_arrival(req(3, "c"))
        assert policy.counters["c"] == 10

    def test_a_tenant_with_more_waiting_has_not_left(self):
        policy = vtc(req(0), req(1))
        admit_next(policy)
        assert policy.last_to_leave is None and list(policy.queues) == ["a"]


class TestServiceBound:
    INPUT, OUTPUT, CAPACITY = 1.0, 2.0, 300

    def backlog(self, seed, count=150):
        rng = np.random.default_rng(seed)
        sizes = {"a": (60, 10), "b": (10, 60), "c": (30, 30)}
        return [
            req(i, tenant, int(rng.integers(1, sizes[tenant][0] + 1)), int(rng.integers(1, sizes[tenant][1] + 1)))
            for i, tenant in enumerate(rng.permutation(["a", "b", "c"] * count).tolist())
        ]

    def gap(self, outcome, first, second):
        """Largest service gap over the time in which both always have something waiting."""
        both = list(itertools.takewhile(lambda s: {first, second} <= s.queued, outcome.history))
        assert len(both) > 100
        service = [
            [self.INPUT * s.input_tokens[t] + self.OUTPUT * s.output_tokens[t] for s in both] for t in (first, second)
        ]
        return largest_service_gap(*service)

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("pair", [("a", "b"), ("a", "c"), ("b", "c")])
    def test_backlogged_tenants_stay_within_the_bound(self, seed, pair):
        outcome = serve(self.backlog(seed), vtc(), self.CAPACITY, unit)
        assert self.gap(outcome, *pair) <= 2 * self.OUTPUT * self.CAPACITY

    def test_first_come_first_served_has_no_such_bound(self):
        # b sends one request for every three of a
        requests = [req(i, "b" if i % 4 == 0 else "a", 20, 20) for i in range(400)]
        fcfs = serve(requests, FirstComeFirstServed(), self.CAPACITY, unit)
        fair = serve(requests, vtc(), self.CAPACITY, unit)
        assert self.gap(fcfs, "a", "b") > 4 * self.OUTPUT * self.CAPACITY
        assert self.gap(fair, "a", "b") <= 2 * self.OUTPUT * self.CAPACITY

    def test_fair_queueing_delivers_every_token(self):
        requests = self.backlog(5, 30)
        outcome = serve(requests, vtc(), self.CAPACITY, unit)
        assert all(len(outcome.token_times_s[r.request_id]) == r.output_tokens for r in requests)


class TestLargestServiceGap:
    def test_hand_example(self):
        # leads 0, 5, -3, 1: the largest change of the lead is 8
        assert largest_service_gap([0, 5, 5, 10], [0, 0, 8, 9]) == 8

    def test_agrees_with_all_pairs(self):
        rng = np.random.default_rng(1)
        a, b = np.cumsum(rng.integers(0, 9, (2, 60)), axis=1).tolist()
        pairs = itertools.combinations(range(60), 2)
        expected = max(abs((a[j] - a[i]) - (b[j] - b[i])) for i, j in pairs)
        assert largest_service_gap(a, b) == expected

    def test_a_constant_lead_is_no_gap(self):
        assert largest_service_gap([100, 110, 130], [0, 10, 30]) == 0

    @pytest.mark.parametrize(("a", "b"), [([], []), ([1, 2], [1])])
    def test_rejects_invalid_histories(self, a, b):
        with pytest.raises(ValueError):
            largest_service_gap(a, b)

    def test_a_single_instant_has_no_gap(self):
        assert largest_service_gap([7], [3]) == 0


class TestFirstThatFits:
    def test_the_head_goes_when_it_fits(self):
        waiting = [req(0, prompt=5, output=5), req(1, prompt=1, output=1)]
        assert first_that_fits(waiting, 10, 0.0, 5.0) == waiting[0]

    def test_a_blocked_head_is_passed_by_the_first_that_fits(self):
        # request 1 has room for its prompt but not for its 5 output tokens
        waiting = [req(0, prompt=50), req(1, prompt=8), req(2, prompt=2), req(3, prompt=1)]
        assert first_that_fits(waiting, 10, 1.0, 5.0) == waiting[2]

    def test_nobody_passes_a_head_that_has_waited_long_enough(self):
        waiting = [req(0, prompt=50, arrival=2.0), req(1, prompt=1, arrival=2.0)]
        assert first_that_fits(waiting, 10, 6.9, 5.0) == waiting[1]
        assert first_that_fits(waiting, 10, 7.0, 5.0) is None
        assert first_that_fits(waiting, 55, 7.0, 5.0) == waiting[0]

    def test_zero_patience_is_strict_order(self):
        assert first_that_fits([req(0, prompt=50), req(1, prompt=1)], 10, 0.0, 0.0) is None

    def test_nobody_fits_or_waits(self):
        assert first_that_fits([req(0, prompt=50)], 10, 0.0, 5.0) is None
        assert first_that_fits([], 10, 0.0, 5.0) is None

    def test_only_the_wait_of_the_head_counts(self):
        waiting = [req(0, prompt=50, arrival=6.0), req(1, prompt=1, arrival=0.0)]
        assert first_that_fits(waiting, 10, 8.0, 5.0) == waiting[1]

    def test_passing_takes_the_first_that_fits_not_the_largest(self):
        waiting = [req(0, prompt=50), req(1, prompt=1), req(2, prompt=5)]
        assert first_that_fits(waiting, 10, 1.0, 5.0) == waiting[1]

    def test_an_impatient_head_also_needs_room_for_its_output(self):
        assert first_that_fits([req(0, prompt=8, output=5)], 10, 9.0, 5.0) is None


def prefill(request):
    return request.prompt_tokens / 10


class TestNextByDeadline:
    def test_the_earliest_deadline_wins_over_the_earliest_arrival(self):
        waiting = [req(0, arrival=0.0, slo=20.0), req(1, arrival=5.0, slo=3.0)]
        choice = next_by_deadline(waiting, 5.0, prefill)
        assert choice.request == waiting[1] and choice.dropped == ()

    def test_ties_go_to_the_earlier_arrival_then_the_smaller_id(self):
        waiting = [req(1, arrival=2.0, slo=8.0), req(4, arrival=1.0, slo=9.0), req(3, arrival=1.0, slo=9.0)]
        assert next_by_deadline(waiting, 2.0, prefill).request == waiting[2]

    def test_drops_what_cannot_be_in_time_any_more(self):
        waiting = [req(0, prompt=30, slo=5.0), req(1, prompt=10, slo=9.0), req(2, prompt=90, slo=8.0)]
        choice = next_by_deadline(waiting, 3.0, prefill)
        assert choice.dropped == (waiting[0], waiting[2])
        assert choice.request == waiting[1]

    def test_a_deadline_met_exactly_is_met(self):
        waiting = [req(0, prompt=20, slo=5.0)]
        choice = next_by_deadline(waiting, 3.0, prefill)
        assert choice.request == waiting[0] and choice.dropped == ()

    def test_requests_without_a_target_go_last_and_are_never_dropped(self):
        waiting = [req(0), req(1, slo=100.0)]
        assert next_by_deadline(waiting, 50.0, prefill).request == waiting[1]
        assert next_by_deadline(waiting[:1], 1e9, prefill).request == waiting[0]

    def test_nobody_left(self):
        assert next_by_deadline([], 0.0, prefill).request is None
        choice = next_by_deadline([req(0, slo=1.0)], 5.0, prefill)
        assert choice.request is None and len(choice.dropped) == 1

    def test_meets_all_deadlines_whenever_some_order_does(self):
        rng = np.random.default_rng(2)
        feasible = 0
        for _ in range(150):
            jobs = [req(i, prompt=int(rng.integers(10, 60)), slo=float(rng.uniform(4, 24))) for i in range(5)]
            possible = any(self.in_time(order) for order in itertools.permutations(jobs))
            clock, left, met = 0.0, list(jobs), 0
            while (choice := next_by_deadline(left, clock, prefill)).request is not None:
                clock += prefill(choice.request)
                met += clock <= choice.request.deadline_s + 1e-9
                left = [job for job in left if job != choice.request and job not in choice.dropped]
            feasible += possible
            assert (met == 5) == possible
        assert 20 < feasible < 130

    @staticmethod
    def in_time(order):
        ends = itertools.accumulate(prefill(job) for job in order)
        return all(end <= job.deadline_s for end, job in zip(ends, order, strict=True))

    def test_waiting_is_not_changed(self):
        waiting = [req(0, slo=1.0), req(1, slo=50.0)]
        before = copy.deepcopy(waiting)
        next_by_deadline(waiting, 5.0, prefill)
        assert waiting == before

    def test_dropped_keeps_queue_order_and_holds_every_hopeless_request(self):
        waiting = [req(5, prompt=90, slo=8.0), req(3, prompt=10, slo=6.0), req(2, prompt=30, slo=5.0)]
        choice = next_by_deadline(waiting, 3.0, prefill)
        assert choice.request == waiting[1]
        assert choice.dropped == (waiting[0], waiting[2])


class TestRoute:
    def test_a_cached_prefix_is_worth_a_longer_queue_up_to_its_length(self):
        assert route([3000, 0], [200, 4000]) == 0
        assert route([3900, 0], [200, 4000]) == 1

    def test_ties_go_to_the_shorter_queue_then_the_smaller_index(self):
        assert route([500, 100, 100], [0, 400, 400]) == 1

    @pytest.mark.parametrize(("queued", "uncached"), [([], []), ([1], [1, 2]), ([-1, 5], [3, 3]), ([1, 5], [3, -3])])
    def test_rejects_invalid_input(self, queued, uncached):
        with pytest.raises(ValueError):
            route(queued, uncached)
