"""The contract every question type implements.

A grader owns the schema of its type-specific fields (`Spec`), declares which of them carry the answer
(`private_fields`), and is the only code that knows how to grade and how to present its type.
"""

from __future__ import annotations

import builtins
from abc import ABC, abstractmethod
from typing import Any, ClassVar, NamedTuple

from pydantic import BaseModel, ConfigDict, ValidationError

from app.domain.content import Question
from app.domain.errors import ContentError


class Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Outcome(NamedTuple):
    correct: bool
    reveal: Any  # the correct answer in a shape the UI can render, sent only after answering


class QuestionGrader[S: Spec](ABC):
    type: ClassVar[str]
    private_fields: ClassVar[frozenset[str]]
    spec_model: builtins.type[S]  # the class attribute `type` shadows the builtin here

    def validate(self, question: Question) -> tuple[str, ...]:
        """Authoring problems in this question, for `verify_content`. Empty means valid."""
        try:
            spec = self.spec_model.model_validate(question.spec)
        except ValidationError as exc:
            return tuple(f"{'.'.join(map(str, e['loc'])) or 'spec'}: {e['msg']}" for e in exc.errors())
        return self._check(spec)

    def public_view(self, question: Question) -> dict[str, Any]:
        """Type-specific data safe to send before the learner answers."""
        return self._public(question.id, self._spec(question))

    def grade(self, question: Question, answer: object) -> Outcome:
        """Raises InvalidInput when `answer` does not have the shape this type expects."""
        return self._grade(question.id, self._spec(question), answer)

    # --- hooks for subclasses ------------------------------------------------

    def _check(self, spec: S) -> tuple[str, ...]:
        del spec
        return ()

    def _public(self, question_id: str, spec: S) -> dict[str, Any]:
        del question_id
        return spec.model_dump(exclude=set(self.private_fields))

    @abstractmethod
    def _grade(self, question_id: str, spec: S, answer: object) -> Outcome: ...

    def _spec(self, question: Question) -> S:
        try:
            return self.spec_model.model_validate(question.spec)
        except ValidationError as exc:
            raise ContentError(f"question '{question.id}' has an invalid '{self.type}' spec") from exc
