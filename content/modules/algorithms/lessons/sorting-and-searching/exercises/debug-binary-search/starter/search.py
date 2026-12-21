"""Binary search helpers used by the batch-size finder and the sampler."""

from __future__ import annotations

from collections.abc import Callable, Sequence


def lower_bound(a: Sequence[float], x: float) -> int:
    """First index i with a[i] >= x, or len(a) if there is none. a is sorted ascending."""
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def upper_bound(a: Sequence[float], x: float) -> int:
    """First index i with a[i] > x, or len(a) if there is none. a is sorted ascending."""
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo


def first_true(lo: int, hi: int, pred: Callable[[int], bool]) -> int:
    """Smallest v in [lo, hi) with pred(v), or hi if none. pred is monotone: once true, true for every larger v.

    pred is only called inside [lo, hi), at most ceil(log2(hi - lo)) + 1 times.
    """
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def sample_index(cumulative: Sequence[float], u: float) -> int:
    """Index of the item that u in [0, total) falls on, where cumulative[i] = p[0] + ... + p[i].

    Item i covers [cumulative[i - 1], cumulative[i]), so an item with probability 0 is never chosen.
    """
    return lower_bound(cumulative, u)
