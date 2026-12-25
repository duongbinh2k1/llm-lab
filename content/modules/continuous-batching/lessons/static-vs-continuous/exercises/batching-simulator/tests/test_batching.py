from __future__ import annotations

import copy
import itertools

import numpy as np
import pytest
from batching import (
    Request,
    SequenceInput,
    batch_efficiency,
    flatten_step,
    run_static_batch,
    simulate_continuous,
    simulate_static,
)


def unit(weight_tokens, cached_tokens):
    """Every step takes one second: times count steps."""
    return 1.0


def linear(weight_tokens, cached_tokens):
    return 0.5 + 0.01 * weight_tokens + 0.0001 * cached_tokens


def requests_of(*rows):
    """Rows of (arrival_s, prompt_tokens, output_tokens); ids count from 0."""
    return [Request(i, *row) for i, row in enumerate(rows)]


def random_requests(seed, count=25):
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(2.0, count))
    return [
        Request(i, float(arrivals[i]), int(rng.integers(1, 30)), int(rng.integers(1, 20)))
        for i in rng.permutation(count)
    ]


def ids_per_step(trace):
    return [step.request_ids for step in trace.steps]


def assert_same_trace(left, right):
    for a, b in zip(left.steps, right.steps, strict=True):
        assert a.request_ids == b.request_ids
        assert (a.weight_tokens, a.cached_tokens) == (b.weight_tokens, b.cached_tokens)
        assert (a.start_s, a.end_s) == pytest.approx((b.start_s, b.end_s))


BOTH = pytest.mark.parametrize("simulate", [simulate_static, simulate_continuous])


class TestBatchEfficiency:
    def test_hand_example(self):
        # 2 rows x 5 steps and 2 rows x 3 steps hold 2 + 5 + 3 + 1 wanted tokens
        assert batch_efficiency([2, 5, 3, 1], 2) == pytest.approx(11 / 16)

    def test_equal_lengths_waste_nothing(self):
        assert batch_efficiency([7] * 12, 4) == pytest.approx(1.0)

    def test_batch_of_one_wastes_nothing(self):
        assert batch_efficiency([3, 90, 1], 1) == pytest.approx(1.0)

    def test_last_batch_may_be_smaller(self):
        assert batch_efficiency([4, 2, 10], 2) == pytest.approx(16 / 18)

    def test_order_of_the_requests_matters(self):
        assert batch_efficiency([1, 1, 9, 9], 2) == pytest.approx(1.0)
        assert batch_efficiency([1, 9, 1, 9], 2) == pytest.approx(20 / 36)

    def test_exponential_lengths_approach_one_over_the_harmonic_number(self):
        lengths = np.ceil(np.random.default_rng(0).exponential(400.0, 80_000)).astype(int).tolist()
        harmonic = sum(1 / k for k in range(1, 9))
        assert batch_efficiency(lengths, 8) == pytest.approx(1 / harmonic, rel=0.02)

    @pytest.mark.parametrize(("lengths", "size"), [([], 2), ([3, 0], 2), ([3], 0)])
    def test_rejects_invalid_input(self, lengths, size):
        with pytest.raises(ValueError):
            batch_efficiency(lengths, size)


class TestFlattenStep:
    def test_a_prompt_beside_two_decoding_sequences(self):
        flat = flatten_step([SequenceInput((50,), 7), SequenceInput((11, 12, 13), 0), SequenceInput((60,), 2)])
        assert flat.token_ids == (50, 11, 12, 13, 60)
        assert flat.positions == (7, 0, 1, 2, 2)
        assert flat.offsets == (0, 1, 4, 5)
        assert flat.logit_indices == (0, 3, 4)

    def test_a_chunk_continues_at_its_cached_length(self):
        flat = flatten_step([SequenceInput((1, 2), 5)])
        assert flat.positions == (5, 6)

    def test_offsets_recover_every_sequence(self):
        rng = np.random.default_rng(1)
        parts = [tuple(rng.integers(0, 100, rng.integers(1, 9)).tolist()) for _ in range(20)]
        flat = flatten_step([SequenceInput(part, 0) for part in parts])
        recovered = [flat.token_ids[a:b] for a, b in itertools.pairwise(flat.offsets)]
        assert recovered == parts

    def test_no_sequences(self):
        flat = flatten_step([])
        assert (flat.token_ids, flat.positions, flat.offsets, flat.logit_indices) == ((), (), (0,), ())

    @pytest.mark.parametrize("bad", [SequenceInput((), 3), SequenceInput((1,), -1)])
    def test_rejects_invalid_sequences(self, bad):
        with pytest.raises(ValueError):
            flatten_step([SequenceInput((1,), 0), bad])


class TestRunStaticBatch:
    def test_rows_and_padding_are_paid_until_the_longest_answer_ends(self):
        steps = run_static_batch(requests_of((0, 10, 1), (0, 4, 3)), 2.0, unit)
        assert [step.weight_tokens for step in steps] == [20, 2, 2]
        assert [step.cached_tokens for step in steps] == [0, 20, 22]
        assert [step.request_ids for step in steps] == [(0, 1), (1,), (1,)]
        assert [(step.start_s, step.end_s) for step in steps] == [(2, 3), (3, 4), (4, 5)]

    def test_step_cost_receives_weight_tokens_then_cached_tokens(self):
        calls = []
        run_static_batch(requests_of((0, 5, 3)), 0.0, lambda x, cached: calls.append((x, cached)) or 1.0)
        assert calls == [(5, 0), (1, 5), (1, 6)]


class TestSimulateStatic:
    def test_a_late_request_waits_for_the_whole_batch(self):
        trace = simulate_static(requests_of((0, 3, 2), (0, 3, 6), (1, 3, 2)), 2, unit)
        assert trace.token_times_s[0] == (1, 2)
        assert trace.token_times_s[1] == (1, 2, 3, 4, 5, 6)
        assert trace.token_times_s[2] == (7, 8)

    def test_does_not_wait_for_the_batch_to_fill(self):
        trace = simulate_static(requests_of((0, 3, 2), (0.5, 3, 1)), 4, unit)
        assert ids_per_step(trace) == [(0,), (0,), (1,)]

    def test_takes_at_most_max_batch_requests(self):
        trace = simulate_static(requests_of(*[(0, 2, 1)] * 5), 2, unit)
        assert ids_per_step(trace) == [(0, 1), (2, 3), (4,)]

    def test_only_requests_that_have_arrived_are_padded_together(self):
        trace = simulate_static(requests_of((0, 3, 1), (5, 100, 1)), 2, unit)
        assert [step.weight_tokens for step in trace.steps] == [3, 100]

    def test_takes_an_arrival_exactly_at_its_start(self):
        trace = simulate_static(requests_of((0, 1, 2), (1, 1, 1), (2, 1, 1)), 2, unit)
        assert ids_per_step(trace) == [(0,), (0,), (1, 2)]

    def test_keeps_arrival_order_not_id_order(self):
        trace = simulate_static([Request(9, 0.0, 1, 2), Request(4, 0.5, 1, 1), Request(2, 1.0, 1, 1)], 2, unit)
        assert ids_per_step(trace) == [(9,), (9,), (4, 2)]


class TestSimulateContinuous:
    def test_a_free_place_is_filled_at_the_next_step(self):
        trace = simulate_continuous(requests_of((0, 3, 2), (0, 3, 6), (1, 3, 2)), 2, unit)
        assert ids_per_step(trace) == [(0, 1), (0, 1), (1, 2), (1, 2), (1,), (1,)]
        assert trace.token_times_s[2] == (3, 4)

    def test_one_step_mixes_prefill_and_decode(self):
        trace = simulate_continuous(requests_of((0, 10, 3), (1, 7, 2)), 4, unit)
        assert [step.weight_tokens for step in trace.steps] == [10, 1 + 7, 1 + 1]
        assert [step.cached_tokens for step in trace.steps] == [0, 10, 11 + 7]

    def test_joining_order_is_kept_in_the_batch(self):
        trace = simulate_continuous([Request(9, 0.0, 1, 5), Request(2, 1.0, 1, 5), Request(4, 2.0, 1, 5)], 3, unit)
        assert trace.steps[2].request_ids == (9, 2, 4)

    def test_a_request_with_one_token_frees_its_place_at_once(self):
        trace = simulate_continuous(requests_of(*[(0, 2, 1)] * 3), 1, unit)
        assert ids_per_step(trace) == [(0,), (1,), (2,)]

    def test_arrivals_during_a_step_join_at_the_next_boundary(self):
        trace = simulate_continuous(requests_of((0, 1, 3), (0.2, 1, 1)), 2, unit)
        assert ids_per_step(trace) == [(0,), (0, 1), (0,)]

    def test_never_runs_more_than_max_batch(self):
        trace = simulate_continuous(random_requests(3), 4, linear)
        assert max(len(step.request_ids) for step in trace.steps) == 4

    def test_starts_requests_in_arrival_order(self):
        requests = random_requests(4)
        trace = simulate_continuous(requests, 3, linear)
        firsts = [trace.token_times_s[r.request_id][0] for r in sorted(requests, key=lambda r: r.arrival_s)]
        assert firsts == sorted(firsts)


class TestBothSimulators:
    @BOTH
    def test_ties_in_arrival_go_to_the_smaller_id(self, simulate):
        trace = simulate([Request(7, 0.0, 1, 1), Request(3, 0.0, 1, 1), Request(5, 0.0, 1, 1)], 1, unit)
        assert ids_per_step(trace) == [(3,), (5,), (7,)]

    @BOTH
    def test_arrival_exactly_at_a_boundary_is_in_time(self, simulate):
        trace = simulate(requests_of((0, 1, 2), (2, 1, 1)), 1, unit)
        assert trace.token_times_s[1] == (3,)

    @BOTH
    def test_clock_jumps_over_idle_time(self, simulate):
        trace = simulate(requests_of((3, 1, 1), (10, 1, 1)), 2, unit)
        assert [(step.start_s, step.end_s) for step in trace.steps] == [(3, 4), (10, 11)]

    @BOTH
    def test_every_request_gets_exactly_its_tokens(self, simulate):
        requests = random_requests(5)
        trace = simulate(requests, 4, linear)
        assert {i: len(times) for i, times in trace.token_times_s.items()} == {
            r.request_id: r.output_tokens for r in requests
        }

    @BOTH
    def test_time_is_the_sum_of_the_step_costs(self, simulate):
        for step in simulate(random_requests(6), 4, linear).steps:
            assert step.end_s - step.start_s == pytest.approx(linear(step.weight_tokens, step.cached_tokens))

    @BOTH
    def test_steps_never_overlap(self, simulate):
        steps = simulate(random_requests(7), 4, linear).steps
        assert all(a.end_s <= b.start_s + 1e-9 for a, b in itertools.pairwise(steps))

    @BOTH
    def test_no_requests(self, simulate):
        trace = simulate([], 4, unit)
        assert trace.steps == () and dict(trace.token_times_s) == {}

    @BOTH
    def test_input_is_not_changed(self, simulate):
        requests = random_requests(8)
        before = copy.deepcopy(requests)
        simulate(requests, 4, linear)
        assert requests == before

    @BOTH
    def test_rejects_invalid_arguments(self, simulate):
        with pytest.raises(ValueError):
            simulate(requests_of((0, 1, 1)), 0, unit)
        with pytest.raises(ValueError):
            simulate([Request(1, 0.0, 1, 1), Request(1, 0.0, 2, 2)], 2, unit)

    def test_agree_for_one_request(self):
        requests = requests_of((1.5, 12, 6))
        assert_same_trace(simulate_static(requests, 4, linear), simulate_continuous(requests, 4, linear))

    def test_agree_for_equal_requests_that_arrive_together(self):
        requests = requests_of(*[(0, 12, 6)] * 4)
        assert_same_trace(simulate_static(requests, 4, linear), simulate_continuous(requests, 4, linear))

    def test_continuous_ends_earlier_on_unequal_lengths(self):
        requests = requests_of(*[(0, 5, tokens) for tokens in [1, 30, 2, 25, 1, 28, 3, 30]])
        static, continuous = simulate_static(requests, 2, linear), simulate_continuous(requests, 2, linear)
        assert continuous.steps[-1].end_s < 0.7 * static.steps[-1].end_s

    @BOTH
    def test_calls_the_step_cost_once_per_step(self, simulate):
        calls = []
        trace = simulate(random_requests(9), 4, lambda x, cached: calls.append((x, cached)) or linear(x, cached))
        assert calls == [(step.weight_tokens, step.cached_tokens) for step in trace.steps]

    @BOTH
    def test_an_arrival_just_after_a_boundary_waits(self, simulate):
        trace = simulate(requests_of((0, 1, 3), (2.0001, 1, 1)), 2, unit)
        assert trace.token_times_s[1] == (4,)
