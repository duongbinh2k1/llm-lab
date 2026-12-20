"""What belongs to the course: only lessons a module lists and exercises a lesson lists.

A folder that exists but is not listed (work in progress, or forgotten) is unreachable through every use case,
so it can neither be served nor collect progress. Every service resolves lessons and exercises through here.
"""

from __future__ import annotations

from app.content.repository import ContentRepository
from app.domain.content import Exercise, Lesson
from app.domain.errors import NotFound


def listed_lesson(content: ContentRepository, module: str, lesson: str) -> Lesson:
    if lesson not in content.module(module).lessons:
        raise NotFound(f"lesson '{lesson}' is not part of module '{module}'")
    return content.lesson(module, lesson)


def listed_exercise(content: ContentRepository, module: str, lesson: str, exercise: str) -> Exercise:
    if exercise not in listed_lesson(content, module, lesson).exercises:
        raise NotFound(f"exercise '{exercise}' is not part of {module}/{lesson}")
    return content.exercise(module, lesson, exercise)
