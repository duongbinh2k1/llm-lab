"""Progress refs: the stable strings progress is stored under.

Every ref in the system is built here and nowhere else. Changing a format orphans stored progress.
"""

from __future__ import annotations

import re
from typing import Final, NamedTuple

SLUG_PATTERN: Final = r"^[a-z0-9][a-z0-9_-]*$"
_SLUG = re.compile(SLUG_PATTERN)
_LESSON_SCOPED = re.compile(r"^(?:read|quiz|exercise):([a-z0-9][a-z0-9_-]*)/([a-z0-9][a-z0-9_-]*)(?:/.*)?$")


class LessonKey(NamedTuple):
    module: str
    lesson: str


def is_slug(value: str) -> bool:
    return bool(_SLUG.fullmatch(value))


def read_ref(module: str, lesson: str) -> str:
    return f"read:{module}/{lesson}"


def quiz_ref(module: str, lesson: str, question: str) -> str:
    return f"quiz:{module}/{lesson}/{question}"


def exercise_ref(module: str, lesson: str, exercise: str) -> str:
    return f"exercise:{module}/{lesson}/{exercise}"


def milestone_ref(module: str, index: int) -> str:
    return f"{module}#{index}"


def note_ref(module: str, lesson: str) -> str:
    return f"{module}/{lesson}"


def lesson_of(ref: str) -> LessonKey | None:
    """The lesson a read/quiz/exercise ref belongs to, or None for other refs."""
    match = _LESSON_SCOPED.fullmatch(ref)
    return LessonKey(match[1], match[2]) if match else None
