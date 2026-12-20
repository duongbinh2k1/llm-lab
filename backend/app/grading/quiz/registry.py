"""Question types, looked up by their `type` string. Adding a type = one grader + one line below."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from app.domain.errors import ContentError
from app.grading.quiz.arrangement import MatchingGrader, OrderingGrader
from app.grading.quiz.base import QuestionGrader
from app.grading.quiz.choice import MultiChoiceGrader, SingleChoiceGrader
from app.grading.quiz.numeric import NumericGrader
from app.grading.quiz.text import CodeOutputGrader, TextGrader

AnyGrader = QuestionGrader[Any]


class GraderRegistry:
    def __init__(self, graders: Iterable[AnyGrader]) -> None:
        self._graders: dict[str, AnyGrader] = {}
        for grader in graders:
            if grader.type in self._graders:
                raise ValueError(f"question type '{grader.type}' registered twice")
            self._graders[grader.type] = grader

    def get(self, question_type: str) -> AnyGrader:
        # Question types come from quiz.yaml, so an unknown one is an authoring error.
        try:
            return self._graders[question_type]
        except KeyError:
            raise ContentError(f"unsupported question type: {question_type!r}") from None

    def types(self) -> tuple[str, ...]:
        return tuple(self._graders)


def default_registry() -> GraderRegistry:
    return GraderRegistry(
        [
            SingleChoiceGrader(),
            MultiChoiceGrader(),
            NumericGrader(),
            TextGrader(),
            CodeOutputGrader(),
            OrderingGrader(),
            MatchingGrader(),
        ]
    )
