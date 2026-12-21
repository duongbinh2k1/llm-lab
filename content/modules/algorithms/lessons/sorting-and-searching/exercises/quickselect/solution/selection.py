"""Quickselect: the k-th smallest item in O(n) expected comparisons, without sorting."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any, Protocol, TypeVar


class SupportsLessThan(Protocol):
    def __lt__(self, other: Any, /) -> bool: ...


T = TypeVar("T", bound=SupportsLessThan)


def select(items: Sequence[T], k: int, rng: random.Random | None = None) -> T:
    """The item at index k of sorted(items) (k from 0). items is not modified; IndexError if k is out of range."""
    if not 0 <= k < len(items):
        raise IndexError(f"k={k} out of range for {len(items)} items")
    if rng is None:
        rng = random.Random()
    current = list(items)
    while True:
        pivot = current[rng.randrange(len(current))]
        smaller: list[T] = []
        equal: list[T] = []
        larger: list[T] = []
        for item in current:  # three-way partition: at most 2 comparisons per item
            if item < pivot:
                smaller.append(item)
            elif pivot < item:
                larger.append(item)
            else:
                equal.append(item)
        if k < len(smaller):
            current = smaller
        elif k < len(smaller) + len(equal):
            return equal[0]
        else:
            k -= len(smaller) + len(equal)
            current = larger


def percentile(values: Sequence[T], q: float, rng: random.Random | None = None) -> T:
    """Nearest-rank percentile: the smallest value with at least q% of the values at or below it."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError(f"q={q} is not in [0, 100]")
    rank = max(1, math.ceil(q / 100 * len(values)))
    return select(values, rank - 1, rng)
