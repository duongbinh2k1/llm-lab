from __future__ import annotations

import math
import random
from collections.abc import Callable

import pytest
from failure_reducer import (
    BisectResult,
    Outcome,
    bisect_flaky,
    classify,
    ddmin,
    highest_hidden_rate,
    repeated,
    repeats_needed,
)

PASS, FAIL, UNRESOLVED = Outcome.PASS, Outcome.FAIL, Outcome.UNRESOLVED


class Script:
    """A trial that plays back fixed outcomes and counts its calls."""

    def __init__(self, *outcomes: Outcome) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, candidate: object) -> Outcome:
        self.calls += 1
        return self.outcomes[self.calls - 1]


class Recorder:
    """A deterministic trial that remembers every candidate it was given."""

    def __init__(self, rule: Callable[[tuple[int, ...]], Outcome]) -> None:
        self.rule = rule
        self.seen: list[tuple[int, ...]] = []

    def __call__(self, candidate: tuple[int, ...]) -> Outcome:
        self.seen.append(tuple(candidate))
        return self.rule(tuple(candidate))


def needs(*wanted: int) -> Callable[[tuple[int, ...]], Outcome]:
    return lambda candidate: FAIL if set(wanted) <= set(candidate) else PASS


# --- repeats_needed and highest_hidden_rate -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rate", "miss", "expected"),
    [(0.76, 0.05, 3), (0.02, 0.05, 149), (0.3, 0.05, 9), (0.99, 0.05, 1), (1, 0.01, 1), (0.5, 0.25, 2)],
)
def test_repeats_by_hand(rate: float, miss: float, expected: int) -> None:
    assert repeats_needed(rate, miss) == expected


def test_repeats_are_enough_and_not_one_too_many() -> None:
    rng = random.Random(1)
    for _ in range(300):
        rate, miss = rng.uniform(0.001, 0.99), rng.uniform(0.0001, 0.5)
        repeats = repeats_needed(rate, miss)
        assert isinstance(repeats, int) and repeats >= 1
        assert (1 - rate) ** repeats <= miss * (1 + 1e-9), (rate, miss, repeats)
        assert repeats == 1 or (1 - rate) ** (repeats - 1) > miss * (1 - 1e-9), (rate, miss, repeats)


@pytest.mark.parametrize(("rate", "miss"), [(0, 0.1), (-0.1, 0.1), (1.1, 0.1), (0.5, 0), (0.5, 1), (1, 0), (1, 1)])
def test_repeats_refuse_impossible_rates(rate: float, miss: float) -> None:
    with pytest.raises(ValueError):
        repeats_needed(rate, miss)


def test_passes_only_bound_the_rate() -> None:
    assert highest_hidden_rate(300, 0.05) == pytest.approx(1 - 0.05 ** (1 / 300), rel=1e-9)
    assert highest_hidden_rate(300, 0.05) == pytest.approx(3 / 300, rel=0.01), "the rule of three"
    assert highest_hidden_rate(1, 0.05) == pytest.approx(0.95)


def test_no_pass_rules_out_nothing() -> None:
    assert highest_hidden_rate(0, 0.05) == 1


def test_the_two_formulas_are_inverse() -> None:
    for passes in (1, 5, 40, 1000):
        rate = highest_hidden_rate(passes, 0.1)
        assert (1 - rate) ** passes == pytest.approx(0.1, rel=1e-6)


@pytest.mark.parametrize(("passes", "miss"), [(-1, 0.1), (5, 0), (5, 1), (0, 1)])
def test_hidden_rate_refuses_bad_arguments(passes: int, miss: float) -> None:
    with pytest.raises(ValueError):
        highest_hidden_rate(passes, miss)


# --- classify -------------------------------------------------------------------------------------------------------


def program(candidate: str) -> object:
    if candidate == "wrong":
        raise AssertionError("row 3 differs")
    if candidate == "other assertion":
        raise AssertionError("bad shape")
    if candidate == "broken":
        raise ImportError("no module")
    if candidate == "stop":
        raise KeyboardInterrupt
    return False


def is_wrong_row(error: Exception) -> bool:
    return isinstance(error, AssertionError) and "differs" in str(error)


def test_only_the_failure_under_study_is_a_fail() -> None:
    trial = classify(program, is_wrong_row)
    assert trial("wrong") is FAIL
    assert trial("other assertion") is UNRESOLVED, "another failure must not steer the reduction"
    assert trial("broken") is UNRESOLVED


def test_any_return_value_is_a_pass() -> None:
    assert classify(program, is_wrong_row)("fine") is PASS


def test_an_interrupt_stops_the_search() -> None:
    with pytest.raises(KeyboardInterrupt):
        classify(program, lambda error: True)("stop")


def test_one_trial_runs_the_program_once() -> None:
    calls: list[int] = []
    classify(calls.append, is_wrong_row)(7)
    assert calls == [7]


# --- repeated -------------------------------------------------------------------------------------------------------


def test_one_failure_among_passes_is_a_failure_and_ends_the_series() -> None:
    script = Script(PASS, PASS, FAIL, PASS, PASS)
    assert repeated(script, 5)("x") is FAIL
    assert script.calls == 3


def test_all_repeats_must_pass() -> None:
    script = Script(*[PASS] * 6)
    assert repeated(script, 4)("x") is PASS
    assert script.calls == 4


def test_one_repeat_is_the_trial_itself() -> None:
    assert [repeated(Script(outcome), 1)("x") for outcome in Outcome] == list(Outcome)


def test_an_unresolved_run_is_not_a_pass() -> None:
    assert repeated(Script(PASS, UNRESOLVED, PASS), 3)("x") is UNRESOLVED


def test_a_failure_after_an_unresolved_run_still_counts() -> None:
    assert repeated(Script(UNRESOLVED, PASS, FAIL), 3)("x") is FAIL


def test_each_candidate_starts_afresh() -> None:
    trial = repeated(Script(UNRESOLVED, PASS, PASS, PASS), 2)
    assert [trial("a"), trial("b")] == [UNRESOLVED, PASS]


@pytest.mark.parametrize("repeats", [0, -2])
def test_repeats_below_one_are_refused_at_once(repeats: int) -> None:
    with pytest.raises(ValueError):
        repeated(Script(PASS), repeats)


# --- ddmin ----------------------------------------------------------------------------------------------------------


def assert_one_minimal(result: tuple[int, ...], rule: Callable[[tuple[int, ...]], Outcome]) -> None:
    assert rule(result) is FAIL, "the reduced case must still fail"
    for i in range(len(result)):
        smaller = result[:i] + result[i + 1 :]
        assert not smaller or rule(smaller) is not FAIL, f"{result[i]} can still be removed"


def test_a_single_culprit_is_found_by_binary_search() -> None:
    for culprit in range(16):
        trial = Recorder(needs(culprit))
        assert ddmin(range(16), trial) == (culprit,)
        assert len(trial.seen) <= 1 + 2 * 4, "one culprit among 16 needs at most 2 log2(16) trials after the first"


def test_two_distant_culprits_keep_their_order() -> None:
    assert ddmin([9, 4, 7, 1, 8, 2], needs(2, 9)) == (9, 2)


def test_every_item_can_be_necessary() -> None:
    assert ddmin(range(5), needs(0, 1, 2, 3, 4)) == (0, 1, 2, 3, 4)


def test_equal_items_are_different_items() -> None:
    def two_large_requests(candidate: tuple[int, ...]) -> Outcome:
        return FAIL if candidate.count(8) >= 2 else PASS

    assert ddmin([1, 8, 1, 8, 8, 1], two_large_requests) == (8, 8)


def test_a_failure_that_is_not_monotone_still_ends_one_minimal() -> None:
    def rule(candidate: tuple[int, ...]) -> Outcome:
        if len(candidate) % 3 == 1 and len(candidate) > 1:
            return UNRESOLVED
        return FAIL if sum(candidate) >= 20 else PASS

    result = ddmin(range(9), rule)
    assert_one_minimal(result, rule)


def test_random_rules_end_failing_one_minimal_and_in_order() -> None:
    rng = random.Random(2)
    for _ in range(200):
        size = rng.randint(1, 14)
        groups = [frozenset(rng.sample(range(size), rng.randint(1, size))) for _ in range(rng.randint(1, 3))]
        blocked = rng.randint(0, size)

        def rule(
            candidate: tuple[int, ...], groups: list[frozenset[int]] = groups, blocked: int = blocked, size: int = size
        ) -> Outcome:
            if any(group <= set(candidate) for group in groups):
                return FAIL
            return UNRESOLVED if blocked in candidate else PASS

        trial = Recorder(rule)
        result = ddmin(range(size), trial)
        assert_one_minimal(result, rule)
        assert list(result) == sorted(result)
        assert len(trial.seen) == len(set(trial.seen)), "no candidate may be tried twice"
        assert trial.seen[0] == tuple(range(size)), "the starting case comes first"
        assert () not in trial.seen, "the empty case is never tried"
        assert len(trial.seen) <= size**2 + 3 * size + 1


def test_unresolved_candidates_are_not_kept() -> None:
    def rule(candidate: tuple[int, ...]) -> Outcome:
        if 0 not in candidate:
            return UNRESOLVED
        return FAIL if 6 in candidate else PASS

    assert ddmin(range(8), rule) == (0, 6)


def test_the_whole_search_for_two_culprits_at_the_ends() -> None:
    trial = Recorder(needs(1, 8))
    assert ddmin(range(1, 9), trial) == (1, 8)
    assert ["".join(map(str, candidate)) for candidate in trial.seen] == [
        *["12345678", "1234", "5678"],
        *["12", "34", "56", "78", "345678", "125678"],  # 125678 fails: three pieces remain
        *["1278"],  # its pieces and the complement 5678 are known; 1278 fails: two pieces
        *["1", "2", "7", "8", "278", "178"],
        *["18"],
    ]


def test_after_a_failing_piece_the_search_starts_again_with_two_halves() -> None:
    def rule(candidate: tuple[int, ...]) -> Outcome:
        if 8 <= len(candidate) < 16:
            return UNRESOLVED
        return needs(5)(candidate)

    trial = Recorder(rule)
    assert ddmin(range(16), trial) == (5,)
    assert [len(candidate) for candidate in trial.seen] == [16, 8, 8, 4, 4, 2, 1, 1]


def test_a_piece_that_fails_is_taken_before_any_complement() -> None:
    trial = Recorder(needs(5))
    ddmin(range(8), trial)
    assert all(len(candidate) <= 4 for candidate in trial.seen[1:]), "halves first, then quarters, then single items"


def test_a_single_failing_item_is_returned_as_it_is() -> None:
    trial = Recorder(needs(3))
    assert ddmin([3], trial) == (3,)
    assert trial.seen == [(3,)]


@pytest.mark.parametrize("outcome", [PASS, UNRESOLVED])
def test_a_start_that_does_not_fail_is_refused(outcome: Outcome) -> None:
    with pytest.raises(ValueError):
        ddmin([1, 2], lambda candidate: outcome)


def test_an_empty_start_is_refused() -> None:
    with pytest.raises(ValueError):
        ddmin([], lambda candidate: FAIL)


def test_the_input_list_is_not_changed() -> None:
    items = [5, 3, 8, 1]
    ddmin(items, needs(8))
    assert items == [5, 3, 8, 1]


def test_missed_failures_leave_extra_items_but_never_a_false_case() -> None:
    culprits, sizes = needs(3, 11), []
    for seed in range(60):
        rng = random.Random(seed)

        def flaky(candidate: tuple[int, ...], rng: random.Random = rng) -> Outcome:
            return FAIL if culprits(candidate) is FAIL and rng.random() < 0.7 else PASS

        result = ddmin(range(16), repeated(flaky, 8))
        assert culprits(result) is FAIL, "a failure that was seen is real, whatever was missed on the way"
        sizes.append(len(result))
    assert sum(size == 2 for size in sizes) >= 55, "eight repeats at a rate of 0.7 almost never miss"


# --- bisect_flaky ---------------------------------------------------------------------------------------------------


class History:
    """Versions v0, v1, ...; from `first_bad` on, a trial fails with probability `rate`."""

    def __init__(self, size: int, first_bad: int, rate: float, seed: int = 0) -> None:
        self.versions = [f"v{i}" for i in range(size)]
        self.first_bad, self.rate, self.rng = first_bad, rate, random.Random(seed)
        self.calls: list[str] = []

    def fails_once(self, version: str) -> bool:
        self.calls.append(version)
        return int(version[1:]) >= self.first_bad and self.rng.random() < self.rate


def test_every_position_is_found_when_the_failure_is_certain() -> None:
    for size in range(2, 40):
        for first_bad in range(1, size):
            history = History(size, first_bad, 1.0)
            result = bisect_flaky(history.versions, history.fails_once, 1, 0.05)
            assert result.first_bad == f"v{first_bad}"
            assert result.repeats == 1
            assert result.trials == len(history.calls) <= 2 + math.ceil(math.log2(size - 1))


def test_the_error_is_shared_by_every_step_and_both_ends() -> None:
    history = History(34, 20, 0.3)
    result = bisect_flaky(history.versions, history.fails_once, 0.3, 0.05)
    # log2(33) rounds up to 6 steps, plus two ends: 0.7^r <= 0.05 / 8 needs r = 15
    assert isinstance(result, BisectResult) and result.repeats == 15
    assert result.repeats > repeats_needed(0.3, 0.05), "9 repeats keep one step safe, not all of them"


def test_wrong_answers_stay_below_the_promised_error() -> None:
    wrong = 0
    for seed in range(1500):
        history = History(34, 1 + seed % 33, 0.3, seed)
        try:
            result = bisect_flaky(history.versions, history.fails_once, 0.3, 0.2)
        except ValueError:
            wrong += 1
        else:
            wrong += result.first_bad != f"v{history.first_bad}"
    assert wrong / 1500 <= 0.2


def test_a_version_is_bad_at_its_first_failure_and_good_after_all_repeats() -> None:
    history = History(3, 1, 1.0)
    result = bisect_flaky(history.versions, history.fails_once, 0.5, 0.1)
    # one step and two ends: 0.5^r <= 0.1 / 3 needs r = 5
    assert result.repeats == 5
    assert sorted(history.calls) == ["v0"] * 5 + ["v1"] + ["v2"]
    assert result == BisectResult("v1", 5, 7)


def test_both_ends_are_checked_before_the_search() -> None:
    history = History(20, 7, 1.0)
    bisect_flaky(history.versions, history.fails_once, 1, 0.05)
    assert set(history.calls[:2]) == {"v0", "v19"}


def test_a_failure_that_is_not_reproduced_is_reported() -> None:
    history = History(10, 99, 1.0)
    with pytest.raises(ValueError):
        bisect_flaky(history.versions, history.fails_once, 0.5, 0.1)
    assert set(history.calls) <= {"v0", "v9"}, "nothing to search when an end is wrong"


def test_an_oldest_version_that_fails_is_reported() -> None:
    history = History(10, 0, 0.5)
    with pytest.raises(ValueError):
        bisect_flaky(history.versions, history.fails_once, 0.5, 0.01)
    assert set(history.calls) <= {"v0", "v9"}


@pytest.mark.parametrize(
    ("size", "rate", "error"),
    [(0, 0.5, 0.1), (1, 0.5, 0.1), (5, 0, 0.1), (5, 1.5, 0.1), (5, 0.5, 0), (5, 1, 1), (5, 0.5, 1.5)],
)
def test_bisect_refuses_bad_arguments(size: int, rate: float, error: float) -> None:
    history = History(size, 1, 1.0)
    with pytest.raises(ValueError):
        bisect_flaky(history.versions, history.fails_once, rate, error)
    assert history.calls == []


def test_two_versions_need_no_search() -> None:
    history = History(2, 1, 1.0)
    assert bisect_flaky(history.versions, history.fails_once, 1, 0.1) == BisectResult("v1", 1, 2)
