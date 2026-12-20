"""Content models: the shape of every YAML file under `content/` (see docs/03-content-model.md)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.domain.refs import SLUG_PATTERN

Slug = Annotated[str, StringConstraints(pattern=SLUG_PATTERN)]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Tag = Literal["CORE", "PRACTICE", "OPTIONAL"]
ExerciseKind = Literal["implement", "debug", "benchmark"]


class _Model(BaseModel):
    """Content is immutable once loaded, and unknown keys are authoring mistakes."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Section(_Model):
    id: Slug
    title: NonEmpty
    tag: Tag
    summary: str = ""
    topics: tuple[str, ...] = ()
    project: str = ""
    milestones: tuple[str, ...] = ()
    module: Slug | None = None


class Phase(_Model):
    id: Slug
    title: NonEmpty
    sections: tuple[Section, ...]


class Roadmap(_Model):
    phases: tuple[Phase, ...]

    def sections(self) -> tuple[Section, ...]:
        return tuple(section for phase in self.phases for section in phase.sections)


class Module(_Model):
    id: Slug
    title: NonEmpty
    summary: str = ""
    section: Slug
    tag: Tag
    estimated_hours: float = Field(ge=0)
    prerequisites: tuple[Slug, ...] = ()
    lessons: tuple[Slug, ...]
    milestones: tuple[NonEmpty, ...] = ()


class Lesson(_Model):
    id: Slug
    title: NonEmpty
    summary: str = ""
    estimated_minutes: int = Field(ge=0)
    objectives: tuple[NonEmpty, ...] = ()
    exercises: tuple[Slug, ...] = ()


QUESTION_COMMON_FIELDS = frozenset({"id", "type", "prompt", "explanation", "hint"})


class Question(_Model):
    """A quiz question. Fields specific to its `type` live in `spec`; its grader owns their schema."""

    id: Slug
    type: NonEmpty
    prompt: NonEmpty
    explanation: NonEmpty
    hint: str | None = None
    spec: Mapping[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> Question:
        common = {key: value for key, value in raw.items() if key in QUESTION_COMMON_FIELDS}
        spec = {key: value for key, value in raw.items() if key not in QUESTION_COMMON_FIELDS}
        return cls.model_validate({**common, "spec": spec})


class Quiz(_Model):
    questions: tuple[Question, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _split_question_specs(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and isinstance(data.get("questions"), list):
            questions = [Question.from_raw(q) if isinstance(q, Mapping) else q for q in data["questions"]]
            return {**data, "questions": questions}
        return data


class Exercise(_Model):
    id: Slug
    title: NonEmpty
    kind: ExerciseKind
    runner: Slug
    instructions: NonEmpty
    files: tuple[NonEmpty, ...] = Field(min_length=1)
    entry: NonEmpty | None = None
    test_entry: NonEmpty | None = None
    flags: tuple[str, ...] = ()
    hints: tuple[NonEmpty, ...] = ()
    timeout_s: int | None = Field(default=None, gt=0)
    requires_gpu: bool = False

    @property
    def entry_file(self) -> str:
        return self.entry or self.files[0]


ExercisePart = Literal["starter", "tests", "solution"]
