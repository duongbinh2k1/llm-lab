"""Request bodies. Responses use the DTOs in `app.domain.views`."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field
from pydantic.types import JsonValue


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerBody(_Body):
    answer: JsonValue


class FilesBody(_Body):
    files: dict[str, str] = Field(default_factory=dict)


class ScratchBody(_Body):
    language: str
    code: str


class MilestoneBody(_Body):
    done: bool


class NoteBody(_Body):
    body: str
