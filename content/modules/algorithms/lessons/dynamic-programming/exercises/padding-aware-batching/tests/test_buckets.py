from __future__ import annotations

import itertools
import random
import signal
from collections import Counter

import pytest
from buckets import best_boundaries, padded_tokens

TEST_TIME_LIMIT_S = 30


def _too_slow(signum: int, frame: object) -> None:
    raise TimeoutError(f"still running after {TEST_TIME_LIMIT_S} s")


@pytest.fixture(autouse=True)
def time_limit():
    previous = signal.signal(signal.SIGALRM, _too_slow)
    signal.alarm(TEST_TIME_LIMIT_S)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


def brute_force(lengths: list[int], k: int) -> int:
    """Try every set of at most k boundaries; cost computed per distinct length, weighted by its count."""
    counts = Counter(lengths)
    values = sorted(counts)
    return min(
        sum(count * min(b for b in boundaries if b >= length) for length, count in counts.items())
        for size in range(min(k, len(values)))
        for inner in itertools.combinations(values[:-1], size)
        for boundaries in [(*inner, values[-1])]
    )


def check_shape(lengths: list[int], k: int, boundaries: list[int]) -> None:
    assert 1 <= len(boundaries) <= k, f"{boundaries}: between 1 and {k} boundaries"
    assert all(a < b for a, b in itertools.pairwise(boundaries)), f"{boundaries}: strictly increasing"
    assert set(boundaries) <= set(lengths), f"{boundaries}: every boundary is one of the lengths"
    assert boundaries[-1] == max(lengths), f"{boundaries}: the last bucket must fit the longest sequence"


def test_small_example():
    lengths = [3, 3, 4, 10, 10, 11]
    assert best_boundaries(lengths, 1) == [11]
    assert best_boundaries(lengths, 2) == [4, 11]
    assert padded_tokens(lengths, [4, 11]) == 4 * 3 + 11 * 3
    assert best_boundaries(lengths, 4) == [3, 4, 10, 11]
    assert best_boundaries(lengths, 10) == [3, 4, 10, 11], "never more buckets than distinct lengths"


def test_against_brute_force():
    rng = random.Random(31)
    for _ in range(300):
        lengths = [rng.randrange(1, 25) for _ in range(rng.randrange(1, 16))]
        k = rng.randrange(1, 6)
        boundaries = best_boundaries(lengths, k)
        check_shape(lengths, k, boundaries)
        assert padded_tokens(lengths, boundaries) == brute_force(lengths, k), (lengths, k, boundaries)


def test_skewed_counts_matter():
    """Many short sequences pull a boundary down; one long one gets its own bucket only if it pays."""
    lengths = [10] * 1000 + [12] * 1000 + [100]
    assert best_boundaries(lengths, 2) == [12, 100]
    assert best_boundaries(lengths, 3) == [10, 12, 100]


def test_input_is_not_reordered_or_mutated():
    lengths = [5, 1, 3, 3, 9]
    before = list(lengths)
    check_shape(lengths, 2, best_boundaries(lengths, 2))
    assert lengths == before


def test_invalid_input():
    assert best_boundaries([], 3) == []
    with pytest.raises(ValueError):
        best_boundaries([1, 2], 0)
    with pytest.raises(ValueError):
        best_boundaries([4, 0, 2], 2)


def test_many_sequences_few_distinct_lengths():
    """100 000 sequences but at most 2048 distinct lengths: the DP state must run over distinct lengths."""
    rng = random.Random(32)
    lengths = [min(2048, int(rng.lognormvariate(5.5, 0.8)) + 1) for _ in range(100_000)]
    boundaries = best_boundaries(lengths, 8)
    check_shape(lengths, 8, boundaries)
    one_bucket = padded_tokens(lengths, [max(lengths)])
    assert padded_tokens(lengths, boundaries) < 0.21 * one_bucket
    powers = padded_tokens(lengths, [64, 128, 256, 512, 1024, 2048])
    assert padded_tokens(lengths, boundaries) < powers, "8 chosen buckets beat 6 powers of two"


def test_optimal_on_a_medium_case():
    """Exhaustive search over 3 inner cuts among 40 values is still cheap; the DP must match it."""
    rng = random.Random(33)
    lengths = [rng.randrange(1, 41) for _ in range(5000)]
    boundaries = best_boundaries(lengths, 4)
    check_shape(lengths, 4, boundaries)
    assert padded_tokens(lengths, boundaries) == brute_force(lengths, 4)
