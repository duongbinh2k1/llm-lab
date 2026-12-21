"""Choose k padding buckets for a set of sequence lengths so that the fewest padded tokens are computed."""

from __future__ import annotations

import bisect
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
    raise NotImplementedError
