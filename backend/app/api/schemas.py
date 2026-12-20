"""Request bodies. Responses use the DTOs in `app.domain.views`.

Validation at the boundary: sizes are capped before any service runs, and every string must be encodable
as UTF-8 (JSON allows lone surrogates such as "\\ud800", which would otherwise crash file and DB writes).
"""

from __future__ import annotations

from typing import Annotated, Final

from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from pydantic.types import JsonValue

MAX_SOURCE_CHARS: Final = 512 * 1024
MAX_FILES: Final = 32
MAX_NAME_CHARS: Final = 255
MAX_NOTE_CHARS: Final = 100_000


def _require_utf8(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("text must be valid Unicode (no lone surrogates)") from None
    return value


Text = Annotated[str, AfterValidator(_require_utf8)]
FileName = Annotated[Text, Field(min_length=1, max_length=MAX_NAME_CHARS)]
Source = Annotated[Text, Field(max_length=MAX_SOURCE_CHARS)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswerBody(_Body):
    answer: JsonValue


class FilesBody(_Body):
    files: dict[FileName, Source] = Field(default_factory=dict, max_length=MAX_FILES)


class ScratchBody(_Body):
    language: Annotated[Text, Field(max_length=32)]
    code: Source


class MilestoneBody(_Body):
    done: bool


class NoteBody(_Body):
    body: Annotated[Text, Field(max_length=MAX_NOTE_CHARS)]
