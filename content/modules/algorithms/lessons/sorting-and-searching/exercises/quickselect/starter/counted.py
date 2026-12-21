"""A value that counts every comparison made with it (used by run.py and the tests)."""

from __future__ import annotations

from functools import total_ordering


class TooManyComparisons(RuntimeError):
    """Raised once Counted.limit comparisons have been made, so a slow algorithm fails fast."""


@total_ordering
class Counted:
    comparisons = 0
    limit: int | None = None  # tests set a budget; None means unlimited
    __slots__ = ("value",)

    @classmethod
    def _count(cls) -> None:
        cls.comparisons += 1
        if cls.limit is not None and cls.comparisons > cls.limit:
            raise TooManyComparisons(f"more than {cls.limit} comparisons")

    def __init__(self, value: float) -> None:
        self.value = value

    def __lt__(self, other: Counted) -> bool:
        Counted._count()
        return self.value < other.value

    def __eq__(self, other: object) -> bool:
        Counted._count()
        return isinstance(other, Counted) and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.value)

    def __repr__(self) -> str:
        return f"Counted({self.value})"
