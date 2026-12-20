"""`text` (short free answer) and `code_output` (what does this snippet print?)."""

from __future__ import annotations

import re
from typing import ClassVar

from pydantic import Field

from app.grading.quiz.answers import as_str
from app.grading.quiz.base import Outcome, QuestionGrader, Spec


def normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def normalize_output(value: str) -> str:
    """Compare printed output line by line, ignoring trailing spaces and trailing blank lines."""
    return "\n".join(line.rstrip() for line in value.strip("\n").splitlines()).rstrip("\n")


class TextSpec(Spec):
    answers: tuple[str, ...] = Field(min_length=1)
    regex: str | None = None


class CodeOutputSpec(Spec):
    code: str = Field(min_length=1)
    answers: tuple[str, ...] = Field(min_length=1)


class TextGrader(QuestionGrader[TextSpec]):
    type: ClassVar[str] = "text"
    private_fields: ClassVar[frozenset[str]] = frozenset({"answers", "regex"})
    spec_model = TextSpec

    def _check(self, spec: TextSpec) -> tuple[str, ...]:
        if spec.regex is None:
            return ()
        try:
            re.compile(spec.regex)
        except re.error as exc:
            return (f"regex does not compile: {exc}",)
        return ()

    def _grade(self, question_id: str, spec: TextSpec, answer: object) -> Outcome:
        given = normalize_text(as_str(answer))
        correct = given in {normalize_text(a) for a in spec.answers} or (
            spec.regex is not None and re.fullmatch(spec.regex, given, re.IGNORECASE) is not None
        )
        return Outcome(correct, spec.answers[0])


class CodeOutputGrader(QuestionGrader[CodeOutputSpec]):
    type: ClassVar[str] = "code_output"
    private_fields: ClassVar[frozenset[str]] = frozenset({"answers"})
    spec_model = CodeOutputSpec

    def _grade(self, question_id: str, spec: CodeOutputSpec, answer: object) -> Outcome:
        given = normalize_output(as_str(answer))
        return Outcome(given in {normalize_output(a) for a in spec.answers}, spec.answers[0])
