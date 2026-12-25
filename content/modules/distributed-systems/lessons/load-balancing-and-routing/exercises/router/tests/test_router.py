from __future__ import annotations

import copy
import random

import pytest
from router import Health, LoadView, Report, Request, RetryBudget, Router, queue_tail, two_choices


def request(number=1, prompt=1000, prefix="", prefix_tokens=0, deadline_s=float("inf")):
    return Request(number, prompt, prefix, prefix_tokens, deadline_s)


def shared(number=1, prompt=6200, deadline_s=float("inf")):
    return Request(number, prompt, "sys", 6000, deadline_s)


def router(machines=3, tokens_per_s=1000.0, fail_after=2, min_share=0.5, ratio=0.1, cap=10.0, grace_s=30.0):
    health = Health(fail_after, rise_after=2, min_share=min_share)
    return Router(range(machines), tokens_per_s, health, RetryBudget(ratio, cap), grace_s)


class TestQueueTail:
    def test_one_choice_is_a_geometric_tail(self):
        assert [queue_tail(0.9, 1, k) for k in range(4)] == pytest.approx([1, 0.9, 0.81, 0.729])

    def test_two_choices_double_the_exponent_each_time(self):
        assert [queue_tail(0.9, 2, k) for k in range(5)] == pytest.approx([1, 0.9, 0.9**3, 0.9**7, 0.9**15])

    @pytest.mark.parametrize("choices", [1, 2, 3])
    def test_fixed_point_balances_arrivals_and_departures(self, choices):
        share = [queue_tail(0.8, choices, k) for k in range(6)]
        for k in range(1, 5):
            arrivals = 0.8 * (share[k - 1] ** choices - share[k] ** choices)
            assert arrivals == pytest.approx(share[k] - share[k + 1])

    def test_an_idle_cluster_has_no_queue(self):
        assert queue_tail(0.0, 2, 0) == 1 and queue_tail(0.0, 2, 3) == 0

    @pytest.mark.parametrize("bad", [(1.0, 2, 1), (-0.1, 2, 1), (0.5, 0, 1), (0.5, 2, -1)])
    def test_bad_input(self, bad):
        with pytest.raises(ValueError):
            queue_tail(*bad)


class TestTwoChoices:
    def test_the_less_loaded_of_the_two_drawn(self):
        load = [5, 3, 9, 1, 7]
        for seed in range(50):
            first, second = random.Random(seed).sample(range(5), 2)
            expected = second if load[second] < load[first] else first
            assert two_choices(range(5), load.__getitem__, random.Random(seed)) == expected

    def test_a_tie_goes_to_the_first_drawn(self):
        for seed in range(20):
            first = random.Random(seed).sample(range(4), 2)[0]
            assert two_choices(range(4), lambda _: 0, random.Random(seed)) == first

    def test_the_worst_machine_gets_nothing(self):
        rng = random.Random(1)
        picks = [two_choices([4, 5, 6], lambda m: m, rng) for _ in range(300)]
        assert 6 not in picks and picks.count(4) > picks.count(5) > 0

    def test_one_machine_needs_no_draw(self):
        rng = random.Random(3)
        state = rng.getstate()
        assert two_choices([7], lambda _: 0, rng) == 7
        assert rng.getstate() == state

    def test_no_machine(self):
        with pytest.raises(ValueError):
            two_choices([], lambda _: 0, random.Random(0))


class TestLoadView:
    def test_unknown_machine_is_idle_and_cold(self):
        view = LoadView()
        assert view.waiting_tokens(3) == 0
        assert view.uncached_tokens(3, shared()) == 6200

    def test_report_gives_load_and_prefixes(self):
        view = LoadView()
        view.on_report(0, Report(1.0, 3000, frozenset({"sys"})))
        assert view.waiting_tokens(0) == 3000
        assert view.uncached_tokens(0, shared()) == 200
        assert view.uncached_tokens(0, Request(2, 6200, "other", 6000)) == 6200

    def test_own_sends_count_until_a_report_contains_them(self):
        view = LoadView()
        view.on_report(0, Report(1.0, 500))
        view.on_send(0, request(1, 100), 1.5)
        view.on_send(0, request(2, 40), 2.5)
        assert view.waiting_tokens(0) == 640
        view.on_report(0, Report(2.0, 700))
        assert view.waiting_tokens(0) == 740

    def test_a_send_at_the_time_of_the_report_is_in_the_report(self):
        view = LoadView()
        view.on_send(0, request(1, 100), 2.0)
        view.on_report(0, Report(2.0, 100))
        assert view.waiting_tokens(0) == 100

    @pytest.mark.parametrize("taken_s", [4.0, 5.0])
    def test_a_report_that_is_not_newer_changes_nothing(self, taken_s):
        view = LoadView()
        view.on_report(0, Report(5.0, 10, frozenset({"sys"})))
        view.on_send(0, request(1, 100), 6.0)
        view.on_report(0, Report(taken_s, 9999))
        assert view.waiting_tokens(0) == 110
        assert view.uncached_tokens(0, shared()) == 200

    def test_the_first_send_of_a_prefix_is_full_price_and_the_next_is_not(self):
        view = LoadView()
        view.on_send(0, shared(1), 1.0)
        assert view.waiting_tokens(0) == 6200
        assert view.uncached_tokens(0, shared(2)) == 200
        view.on_send(0, shared(2), 1.1)
        assert view.waiting_tokens(0) == 6400

    def test_a_new_report_corrects_a_prefix_that_was_evicted(self):
        view = LoadView()
        view.on_send(0, shared(1), 1.0)
        view.on_report(0, Report(2.0, 0, frozenset()))
        assert view.uncached_tokens(0, shared(2)) == 6200
        view.on_report(0, Report(3.0, 0, frozenset({"sys"})))
        view.on_report(0, Report(4.0, 0, frozenset()))
        assert view.uncached_tokens(0, shared(2)) == 6200

    def test_requests_without_a_prefix_share_nothing(self):
        view = LoadView()
        view.on_send(0, request(1), 1.0)
        assert view.uncached_tokens(0, Request(2, 1000, "", 400)) == 1000

    def test_machines_are_separate(self):
        view = LoadView()
        view.on_send(0, shared(1), 1.0)
        assert view.waiting_tokens(1) == 0 and view.uncached_tokens(1, shared(2)) == 6200


class TestCheapest:
    def test_a_warm_machine_wins_until_its_queue_is_longer_than_the_prefix(self):
        view = LoadView()
        view.on_report(0, Report(1.0, 3000, frozenset({"sys"})))
        view.on_report(1, Report(1.0, 0))
        assert view.cheapest([0, 1], shared()) == 0
        view.on_report(0, Report(2.0, 6001, frozenset({"sys"})))
        assert view.cheapest([0, 1], shared()) == 1

    def test_equal_cost_goes_to_the_shorter_queue(self):
        view = LoadView()
        view.on_report(0, Report(1.0, 6000, frozenset({"sys"})))
        view.on_report(1, Report(1.0, 0))
        assert view.cheapest([0, 1], shared()) == 1

    def test_full_tie_goes_to_the_smaller_number(self):
        assert LoadView().cheapest([2, 1, 3], request()) == 1

    def test_only_the_given_machines(self):
        view = LoadView()
        view.on_report(2, Report(1.0, 50))
        assert view.cheapest({2}, request()) == 2
        with pytest.raises(ValueError):
            view.cheapest([], request())

    def test_no_herd_between_two_reports(self):
        view = LoadView()
        for machine, waiting in enumerate([0, 400, 800, 1200]):
            view.on_report(machine, Report(0.0, waiting))
        for number in range(100):
            item = request(number, 100)
            view.on_send(view.cheapest(range(4), item), item, 0.5)
        loads = [view.waiting_tokens(machine) for machine in range(4)]
        assert sum(loads) == 2400 + 100 * 100
        assert max(loads) - min(loads) <= 100


class TestHealth:
    def test_down_after_failures_in_a_row(self):
        health = Health(3, 2, 0.0)
        for _ in range(2):
            health.on_result(1, False)
        assert health.usable([0, 1]) == [0, 1]
        health.on_result(1, False)
        assert health.usable([0, 1]) == [0]

    def test_a_success_ends_the_row(self):
        health = Health(2, 1, 0.0)
        for ok in (False, True, False, True, False):
            health.on_result(1, ok)
        assert health.usable([0, 1]) == [0, 1]

    def test_up_again_after_successes_in_a_row(self):
        health = Health(1, 2, 0.0)
        health.on_result(1, False)
        for ok in (True, False, True):
            health.on_result(1, ok)
        assert health.usable([0, 1]) == [0]
        health.on_result(1, True)
        assert health.usable([0, 1]) == [0, 1]

    def test_the_count_starts_again_after_a_change(self):
        health = Health(2, 1, 0.0)
        for ok in (False, False, True, False):
            health.on_result(1, ok)
        assert health.usable([0, 1]) == [0, 1]

    def test_machines_do_not_share_a_row(self):
        health = Health(2, 1, 0.0)
        health.on_result(0, False)
        health.on_result(1, False)
        assert health.usable([0, 1]) == [0, 1]

    def test_a_share_between_two_numbers_of_machines(self):
        health = Health(1, 1, 0.5)
        health.on_result(0, False)
        assert health.usable([0, 1, 2]) == [1, 2]
        health.on_result(1, False)
        assert health.usable([0, 1, 2]) == [0, 1, 2], "one of three is less than half"

    def test_too_few_healthy_machines_open_the_whole_pool(self):
        health = Health(1, 1, 0.5)
        health.on_result(3, False)
        health.on_result(1, False)
        assert health.usable([3, 2, 1, 0]) == [2, 0]  # exactly half: still believed
        health.on_result(2, False)
        assert health.usable([3, 2, 1, 0]) == [3, 2, 1, 0]

    def test_all_down_falls_back_to_all_even_without_a_share(self):
        health = Health(1, 1, 0.0)
        health.on_result(0, False)
        assert health.usable([0]) == [0]

    def test_empty_pool(self):
        assert Health(1, 1, 0.5).usable([]) == []


class TestRetryBudget:
    def test_starts_full_and_pays_whole_retries(self):
        budget = RetryBudget(0.1, 2.0)
        assert [budget.try_retry() for _ in range(3)] == [True, True, False]
        assert budget.balance == 0

    def test_a_refusal_costs_nothing(self):
        budget = RetryBudget(0.5, 1.5)
        assert budget.try_retry() and not budget.try_retry()
        budget.on_first_attempt()
        assert budget.balance == 1.0 and budget.try_retry()

    def test_never_above_the_cap(self):
        budget = RetryBudget(0.5, 2.0)
        for _ in range(100):
            budget.on_first_attempt()
        assert budget.balance == 2.0

    def test_the_last_payment_fills_the_budget(self):
        budget = RetryBudget(0.75, 1.5)
        assert budget.try_retry()
        budget.on_first_attempt()
        budget.on_first_attempt()
        assert budget.balance == 1.5

    def test_share_of_retries_when_everything_fails(self):
        budget = RetryBudget(0.125, 4.0)
        retries = 0
        for _ in range(800):
            budget.on_first_attempt()
            retries += sum(budget.try_retry() for _ in range(2))
        assert 100 <= retries <= 104


class TestRoute:
    def test_sends_are_remembered(self):
        front = router(2)
        assert [front.route(request(i), 0.0) for i in range(4)] == [0, 1, 0, 1]
        assert front.view.waiting_tokens(0) == 2000
        assert sorted(front.in_flight) == [0, 1, 2, 3]

    def test_only_requests_that_are_sent_pay_into_the_budget(self):
        front = router(ratio=0.25, cap=1.0)
        front.budget.balance = 0.0
        front.route(request(1), 0.0)
        assert front.budget.balance == 0.25
        assert front.route(request(2, deadline_s=0.0), 0.0) is None
        assert front.budget.balance == 0.25

    def test_deadline_counts_the_queue_and_the_uncached_part(self):
        front = router(1)
        front.view.on_report(0, Report(0.0, 3000, frozenset({"sys"})))
        # 3000 tokens wait, 500 are not cached: 3.5 s of work
        assert front.route(shared(1, prompt=6500, deadline_s=13.25), 10.0) is None
        assert front.in_flight == {} and front.view.waiting_tokens(0) == 3000
        assert front.route(shared(2, prompt=6500, deadline_s=13.5), 10.0) == 0

    def test_down_machines_get_nothing(self):
        front = router(3)
        for _ in range(2):
            front.health.on_result(0, False)
        assert {front.route(request(i), 0.0) for i in range(6)} == {1, 2}

    def test_tried_machines_do_not_open_the_pool(self):
        front = router(4, fail_after=1, min_share=0.6)
        front.health.on_result(3, False)
        front.view.on_report(2, Report(0.0, 500))
        assert front.pick(request(1), 0.0, tried=[0, 1]) == 2

    def test_pick_changes_nothing(self):
        front = router(2)
        front.route(request(1), 0.0)
        before = copy.deepcopy((front.view.sent, front.budget.balance, front.in_flight, front.health.streak))
        assert front.pick(request(2), 0.0) == 1
        assert front.pick(request(2), 0.0, tried=[1]) == 0
        assert front.pick(request(2), 0.0, tried=[0, 1]) is None
        assert (front.view.sent, front.budget.balance, front.in_flight, front.health.streak) == before


class TestFailure:
    def test_retry_goes_to_a_machine_that_was_not_tried(self):
        front = router(3, fail_after=5)
        assert front.route(request(1), 0.0) == 0
        front.view.on_report(1, Report(1.0, 9000))
        assert front.on_failure(1, 1.0, 0) == 2
        assert front.view.waiting_tokens(2) == 1000
        assert front.on_failure(1, 2.0, 0) == 1
        assert front.on_failure(1, 3.0, 0) is None
        assert front.in_flight == {}
        assert front.budget.balance == 8.0  # two retries were sent, the third attempt had nowhere to go

    def test_no_retry_after_the_first_token(self):
        front = router()
        front.route(request(1), 0.0)
        assert front.on_failure(1, 1.0, tokens_delivered=1) is None
        assert front.in_flight == {} and front.budget.balance == 10.0
        assert front.health.streak[0] == 1

    def test_no_retry_that_misses_the_deadline_and_no_payment_for_it(self):
        front = router()
        front.route(request(1, deadline_s=1.5), 0.0)
        assert front.on_failure(1, 0.6, 0) is None
        assert front.budget.balance == 10.0 and front.in_flight == {}

    def test_no_retry_without_budget(self):
        front = router(ratio=0.0, cap=1.0)
        front.route(request(1), 0.0)
        front.route(request(2), 0.0)
        assert front.on_failure(1, 0.1, 0) is not None
        waiting = [front.view.waiting_tokens(machine) for machine in range(3)]
        assert front.on_failure(2, 0.1, 0) is None
        assert [front.view.waiting_tokens(machine) for machine in range(3)] == waiting

    def test_a_retry_does_not_pay_into_the_budget(self):
        front = router(ratio=1.0, cap=5.0)
        front.route(request(1), 0.0)
        front.on_failure(1, 0.0, 0)
        assert front.budget.balance == 4.0

    def test_failures_take_the_machine_out_and_answers_bring_it_back(self):
        front = router(3)
        for number in (1, 2):
            front.view = LoadView()
            assert front.route(request(number), 0.0) == 0
            front.on_failure(number, 0.0, 0)
        front.view = LoadView()
        assert front.route(request(3), 0.0) == 1
        front.on_done(3)
        assert front.health.down == {0}
        for _ in range(2):
            front.health.on_result(0, True)
        front.view = LoadView()
        assert front.route(request(4), 0.0) == 0

    def test_success_ends_a_row_of_failures(self):
        front = router(1)
        for number, ok in enumerate((False, True, False)):
            front.route(request(number), 0.0)
            if ok:
                front.on_done(number)
            else:
                front.on_failure(number, 0.0, 0)
        assert front.health.down == set() and front.in_flight == {}

    def test_a_dead_cluster_gets_few_extra_attempts(self):
        front = router(4, ratio=0.1, cap=5.0, min_share=0.5)
        attempts = 0
        for number in range(1000):
            machine = front.route(request(number), float(number))
            while machine is not None:
                attempts += 1
                machine = front.on_failure(number, float(number), 0)
        assert 1090 <= attempts <= 1106


class TestDrain:
    def test_a_draining_machine_gets_nothing_new_but_keeps_its_work(self):
        front = router(2)
        assert front.route(request(1), 0.0) == 0
        front.drain(0, 1.0)
        assert [front.route(request(i), 1.0) for i in (2, 3)] == [1, 1]
        assert not front.may_stop(0, 2.0)
        front.on_done(1)
        assert front.may_stop(0, 2.0)

    def test_grace_ends_the_wait(self):
        front = router(2, grace_s=30.0)
        front.route(request(1), 0.0)
        front.drain(0, 10.0)
        front.drain(0, 35.0)
        assert not front.may_stop(0, 39.9)
        assert front.may_stop(0, 40.0)

    def test_a_machine_in_service_may_not_stop(self):
        assert not router().may_stop(0, 100.0)

    def test_a_retry_moves_the_work_away(self):
        front = router(2)
        front.route(request(1), 0.0)
        front.drain(0, 0.0)
        assert front.on_failure(1, 0.5, 0) == 1
        assert front.may_stop(0, 0.5)

    def test_draining_machines_do_not_count_as_dead(self):
        front = router(4, fail_after=1, min_share=0.6)
        front.drain(0, 0.0)
        front.health.on_result(0, False)
        front.health.on_result(1, False)
        assert {front.route(request(i), 0.0) for i in range(6)} == {2, 3}

    def test_draining_wins_over_failing_open(self):
        front = router(2, fail_after=1)
        front.drain(0, 0.0)
        front.health.on_result(1, False)
        assert front.route(request(1), 0.0) == 1
        front.drain(1, 0.0)
        assert front.route(request(2), 0.0) is None
