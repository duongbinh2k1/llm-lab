"""`single` and `multi`: pick one option, or exactly the right set of options."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from app.grading.quiz.answers import as_int, as_int_list
from app.grading.quiz.base import Outcome, QuestionGrader, Spec


class SingleSpec(Spec):
    options: tuple[str, ...] = Field(min_length=2)
    answer: int


class MultiSpec(Spec):
    options: tuple[str, ...] = Field(min_length=2)
    answer: tuple[int, ...] = Field(min_length=1)


def _option_problems(options: tuple[str, ...], indices: tuple[int, ...]) -> tuple[str, ...]:
    problems: list[str] = []
    if len(set(options)) != len(options):
        problems.append("options contain duplicates")
    problems.extend(f"answer index {i} is out of range" for i in indices if not 0 <= i < len(options))
    if len(set(indices)) != len(indices):
        problems.append("answer contains duplicate indices")
    return tuple(problems)


class SingleChoiceGrader(QuestionGrader[SingleSpec]):
    type: ClassVar[str] = "single"
    private_fields: ClassVar[frozenset[str]] = frozenset({"answer"})
    spec_model = SingleSpec

    def _check(self, spec: SingleSpec) -> tuple[str, ...]:
        return _option_problems(spec.options, (spec.answer,))

    def _grade(self, question_id: str, spec: SingleSpec, answer: object) -> Outcome:
        return Outcome(as_int(answer) == spec.answer, spec.answer)


class MultiChoiceGrader(QuestionGrader[MultiSpec]):
    type: ClassVar[str] = "multi"
    private_fields: ClassVar[frozenset[str]] = frozenset({"answer"})
    spec_model = MultiSpec

    def _check(self, spec: MultiSpec) -> tuple[str, ...]:
        return _option_problems(spec.options, spec.answer)

    def _grade(self, question_id: str, spec: MultiSpec, answer: object) -> Outcome:
        return Outcome(set(as_int_list(answer)) == set(spec.answer), sorted(spec.answer))
