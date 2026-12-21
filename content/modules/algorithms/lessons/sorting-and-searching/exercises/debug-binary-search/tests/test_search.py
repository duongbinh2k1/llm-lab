from __future__ import annotations

import bisect
import itertools
import math
import random
import signal

import pytest
from search import first_true, lower_bound, sample_index, upper_bound

TEST_TIME_LIMIT_S = 5


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(f"still running after {TEST_TIME_LIMIT_S} s: does the range [lo, hi) shrink on every step?")


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def sorted_cases() -> list[list[int]]:
    rng = random.Random(1)
    cases = [[], [5], [5, 5], [1, 2], [1, 1, 2, 2, 2, 3]]
    cases += [sorted(rng.randrange(10) for _ in range(rng.randrange(1, 30))) for _ in range(200)]
    return cases


def test_lower_bound():
    for a in sorted_cases():
        for x in range(-1, 12):
            assert lower_bound(a, x) == bisect.bisect_left(a, x), f"lower_bound({a}, {x})"


def test_lower_bound_past_the_end():
    assert lower_bound([1, 2, 3], 9) == 3, "no element >= x: the answer is len(a)"
    assert lower_bound([], 1) == 0


def test_upper_bound():
    for a in sorted_cases():
        for x in range(-1, 12):
            assert upper_bound(a, x) == bisect.bisect_right(a, x), f"upper_bound({a}, {x})"


def test_count_of_a_value():
    a = [1, 3, 3, 3, 3, 8]
    assert upper_bound(a, 3) - lower_bound(a, 3) == 4


def checked(lo: int, hi: int, threshold: int) -> tuple[list[int], object]:
    calls: list[int] = []

    def pred(v: int) -> bool:
        assert lo <= v < hi, f"pred({v}) called outside [{lo}, {hi})"
        calls.append(v)
        return v >= threshold

    return calls, pred


def test_first_true():
    rng = random.Random(2)
    cases = [(0, 1, 0), (0, 1, 1), (0, 2, 1), (5, 6, 9), (0, 10, 0), (0, 10, 10), (3, 3, 0)]
    cases += [
        (lo, lo + n, lo + rng.randrange(n + 1))
        for lo, n in ((rng.randrange(-50, 50), rng.randrange(1, 300)) for _ in range(300))
    ]
    for lo, hi, threshold in cases:
        calls, pred = checked(lo, hi, threshold)
        got = first_true(lo, hi, pred)
        expected = min(max(threshold, lo), hi)
        assert got == expected, f"first_true({lo}, {hi}) with pred = v >= {threshold}: got {got}, expected {expected}"
        limit = math.ceil(math.log2(hi - lo)) + 1 if hi > lo else 0
        assert len(calls) <= limit, f"{len(calls)} calls to pred on a range of {hi - lo}; at most {limit}"


def test_first_true_on_a_large_range():
    calls, pred = checked(0, 2**40, 123_456_789)
    assert first_true(0, 2**40, pred) == 123_456_789
    assert len(calls) <= 41


@pytest.mark.parametrize("probs", [[0.25, 0.0, 0.25, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
def test_sample_index_never_picks_zero_probability(probs):
    cumulative = list(itertools.accumulate(probs))
    for k in range(1000):
        u = k / 1000
        i = sample_index(cumulative, u)
        assert probs[i] > 0, f"probabilities {probs}, u={u}: picked item {i}, whose probability is 0"
        assert (cumulative[i - 1] if i else 0.0) <= u < cumulative[i], f"u={u} is not inside item {i}'s interval"


def test_sample_index_boundaries():
    cumulative = [0.5, 0.8, 1.0]
    assert [sample_index(cumulative, u) for u in (0.0, 0.49, 0.5, 0.79, 0.8, 0.999)] == [0, 0, 1, 1, 2, 2]
