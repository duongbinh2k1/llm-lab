"""Levenshtein distance, an alignment that achieves it, and word error rate."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import NamedTuple


class Op(NamedTuple):
    kind: str  # "equal", "sub", "del" (item of a dropped) or "ins" (item of b added)
    a: Hashable | None
    b: Hashable | None


def distance(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Fewest insertions, deletions and substitutions turning a into b, in O(min(len(a), len(b))) memory."""
    if len(b) > len(a):
        a, b = b, a  # the distance is symmetric; keep the shorter sequence as the row
    previous = list(range(len(b) + 1))  # row i holds the distances from a[:i] to every b[:j]
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def align(a: Sequence[Hashable], b: Sequence[Hashable]) -> list[Op]:
    """One cheapest edit script from a to b. Walking back from the end, ties prefer equal, then ins, then del, then sub."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        table[i][0] = i
    for j in range(len(b) + 1):
        table[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops: list[Op] = []
    i, j = len(a), len(b)
    while i or j:
        if i and j and a[i - 1] == b[j - 1] and table[i][j] == table[i - 1][j - 1]:
            ops.append(Op("equal", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif j and table[i][j] == table[i][j - 1] + 1:
            ops.append(Op("ins", None, b[j - 1]))
            j -= 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            ops.append(Op("del", a[i - 1], None))
            i -= 1
        else:
            ops.append(Op("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
    ops.reverse()
    return ops


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: word-level distance divided by the number of reference words."""
    words = reference.split()
    if not words:
        raise ValueError("the reference has no words")
    return distance(words, hypothesis.split()) / len(words)
