"""Choose k padding buckets for a set of sequence lengths so that the fewest padded tokens are computed."""

from __future__ import annotations

import bisect
from collections import Counter
from collections.abc import Sequence


def padded_tokens(lengths: Sequence[int], boundaries: Sequence[int]) -> int:
    """Tokens computed when every sequence is padded up to the smallest boundary that fits it."""
    total = 0
    for length in lengths:
        index = bisect.bisect_left(boundaries, length)
        if index == len(boundaries):
            raise ValueError(f"no bucket fits length {length}")
        total += boundaries[index]
    return total


def best_boundaries(lengths: Sequence[int], k: int) -> list[int]:
    """At most k increasing boundaries, each one of the lengths, that minimize padded_tokens(lengths, boundaries)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if any(length < 1 for length in lengths):
        raise ValueError("lengths must be positive")
    if not lengths:
        return []
    counts = Counter(lengths)
    values = sorted(counts)  # the state runs over distinct lengths, not over sequences
    m = len(values)
    below = [0]  # below[i] = number of sequences with one of the i smallest lengths
    for value in values:
        below.append(below[-1] + counts[value])

    def group_cost(i: int, j: int) -> int:
        """Values[i..j] share one bucket whose boundary is values[j]."""
        return (below[j + 1] - below[i]) * values[j]

    # best[b][j]: cheapest way to cover values[0..j] with b buckets, the last boundary being values[j]
    infinity = float("inf")
    best = [[infinity] * m for _ in range(min(k, m) + 1)]
    choice = [[-1] * m for _ in range(min(k, m) + 1)]
    for j in range(m):
        best[1][j] = group_cost(0, j)
    for b in range(2, min(k, m) + 1):
        for j in range(b - 1, m):
            for i in range(b - 2, j):  # values[0..i] use b - 1 buckets, values[i+1..j] the last one
                cost = best[b - 1][i] + group_cost(i + 1, j)
                if cost < best[b][j]:
                    best[b][j], choice[b][j] = cost, i
    buckets = min(range(1, min(k, m) + 1), key=lambda b: best[b][m - 1])
    boundaries = []
    j = m - 1
    for b in range(buckets, 0, -1):
        boundaries.append(values[j])
        j = choice[b][j]
    boundaries.reverse()
    return boundaries
