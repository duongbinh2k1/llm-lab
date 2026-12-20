"""`ordering` (put steps in order) and `matching` (pair left with right).

The learner sees items under opaque ids and in a shuffled order. The shuffle is seeded by the question id,
so it is stable across reloads, and it never equals the correct order.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import Any, ClassVar, Final

from pydantic import Field

from app.grading.quiz.answers import as_str_list, as_str_mapping
from app.grading.quiz.base import Outcome, QuestionGrader, Spec

_MIN_SHUFFLABLE: Final = 2


def opaque_id(question_id: str, side: str, text: str) -> str:
    """An id that does not reveal the item's position in the correct answer."""
    digest = hashlib.sha256(f"{question_id}\0{side}\0{text}".encode()).hexdigest()
    return f"{side[0]}{digest[:10]}"


def stable_shuffle[T](items: Sequence[T], seed: str) -> list[T]:
    """Deterministic permutation of `items` that differs from the original order whenever len >= 2."""
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)  # noqa: S311 - presentation order, not security
    if len(shuffled) >= _MIN_SHUFFLABLE and shuffled == list(items):
        shuffled = shuffled[1:] + shuffled[:1]
    return shuffled


def _duplicates(values: Sequence[str], label: str) -> tuple[str, ...]:
    return (f"{label} contain duplicates",) if len(set(values)) != len(values) else ()


class OrderingSpec(Spec):
    items: tuple[str, ...] = Field(min_length=2)  # written in the correct order


class Pair(Spec):
    left: str
    right: str


class MatchingSpec(Spec):
    pairs: tuple[Pair, ...] = Field(min_length=2)


class OrderingGrader(QuestionGrader[OrderingSpec]):
    type: ClassVar[str] = "ordering"
    private_fields: ClassVar[frozenset[str]] = frozenset({"items"})
    spec_model = OrderingSpec

    def _check(self, spec: OrderingSpec) -> tuple[str, ...]:
        return _duplicates(spec.items, "items")

    def _public(self, question_id: str, spec: OrderingSpec) -> dict[str, Any]:
        items = [{"id": opaque_id(question_id, "item", text), "text": text} for text in spec.items]
        return {"items": stable_shuffle(items, question_id)}

    def _grade(self, question_id: str, spec: OrderingSpec, answer: object) -> Outcome:
        correct_ids = [opaque_id(question_id, "item", text) for text in spec.items]
        return Outcome(as_str_list(answer) == correct_ids, correct_ids)


class MatchingGrader(QuestionGrader[MatchingSpec]):
    type: ClassVar[str] = "matching"
    private_fields: ClassVar[frozenset[str]] = frozenset({"pairs"})
    spec_model = MatchingSpec

    def _check(self, spec: MatchingSpec) -> tuple[str, ...]:
        lefts = [pair.left for pair in spec.pairs]
        rights = [pair.right for pair in spec.pairs]
        return _duplicates(lefts, "left items") + _duplicates(rights, "right items")

    def _public(self, question_id: str, spec: MatchingSpec) -> dict[str, Any]:
        left = [{"id": opaque_id(question_id, "left", p.left), "text": p.left} for p in spec.pairs]
        right = [{"id": opaque_id(question_id, "right", p.right), "text": p.right} for p in spec.pairs]
        return {"left": left, "right": stable_shuffle(right, question_id)}

    def _grade(self, question_id: str, spec: MatchingSpec, answer: object) -> Outcome:
        expected = {
            opaque_id(question_id, "left", pair.left): opaque_id(question_id, "right", pair.right)
            for pair in spec.pairs
        }
        return Outcome(as_str_mapping(answer) == expected, expected)
