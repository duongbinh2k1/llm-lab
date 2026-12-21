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
    raise NotImplementedError


def align(a: Sequence[Hashable], b: Sequence[Hashable]) -> list[Op]:
    """One cheapest edit script from a to b. Walking back from the end, ties prefer equal, then ins, then del, then sub."""
    raise NotImplementedError


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate: word-level distance divided by the number of reference words."""
    raise NotImplementedError
