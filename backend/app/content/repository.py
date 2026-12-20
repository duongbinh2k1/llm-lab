"""Reads the `content/` tree into domain models.

Files are re-read on every call on purpose: editing content only needs a page reload, never a restart.
The tree is small and local, so the cost is negligible.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ValidationError

from app.domain.content import Exercise, ExercisePart, Lesson, Module, Question, Quiz, Roadmap
from app.domain.errors import ContentError, InvalidInput, NotFound
from app.domain.refs import is_slug

ROADMAP_FILE: Final = "roadmap.yaml"
MODULES_DIR: Final = "modules"
LESSONS_DIR: Final = "lessons"
EXERCISES_DIR: Final = "exercises"


class ContentRepository:
    def __init__(self, root: Path) -> None:
        self._root = root

    # --- documents -----------------------------------------------------------

    def roadmap(self) -> Roadmap:
        return _load(self._root / ROADMAP_FILE, Roadmap)

    def module(self, module: str) -> Module:
        path = self._module_dir(module) / "module.yaml"
        return _load_with_id(path, Module, expected_id=module)

    def lesson(self, module: str, lesson: str) -> Lesson:
        path = self._lesson_dir(module, lesson) / "lesson.yaml"
        return _load_with_id(path, Lesson, expected_id=lesson)

    def theory(self, module: str, lesson: str) -> str:
        path = self._lesson_dir(module, lesson) / "theory.md"
        if not path.is_file():
            raise ContentError(f"{path}: missing theory.md")
        return path.read_text(encoding="utf-8")

    def questions(self, module: str, lesson: str) -> tuple[Question, ...]:
        path = self._lesson_dir(module, lesson) / "quiz.yaml"
        if not path.is_file():
            return ()
        return _load(path, Quiz).questions

    def question(self, module: str, lesson: str, question: str) -> Question:
        _require_slug(question, "question")
        for candidate in self.questions(module, lesson):
            if candidate.id == question:
                return candidate
        raise NotFound(f"question '{question}' not found in {module}/{lesson}")

    def exercise(self, module: str, lesson: str, exercise: str) -> Exercise:
        path = self._exercise_dir(module, lesson, exercise) / "exercise.yaml"
        return _load_with_id(path, Exercise, expected_id=exercise)

    def exercise_files(self, module: str, lesson: str, exercise: str, part: ExercisePart) -> Mapping[str, str]:
        """Every file under starter/, tests/ or solution/, keyed by POSIX path relative to that folder."""
        folder = self._exercise_dir(module, lesson, exercise) / part
        if not folder.is_dir():
            raise NotFound(f"{module}/{lesson}/{exercise} has no {part}/")
        return {
            path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
            for path in sorted(folder.rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        }

    # --- directory listings (used by verify_content to find orphans) ---------

    def module_dirs(self) -> tuple[str, ...]:
        return _child_dirs(self._root / MODULES_DIR)

    def lesson_dirs(self, module: str) -> tuple[str, ...]:
        return _child_dirs(self._module_dir(module) / LESSONS_DIR)

    def exercise_dirs(self, module: str, lesson: str) -> tuple[str, ...]:
        return _child_dirs(self._lesson_dir(module, lesson) / EXERCISES_DIR)

    # --- paths ---------------------------------------------------------------

    def _module_dir(self, module: str) -> Path:
        _require_slug(module, "module")
        return _existing_dir(self._root / MODULES_DIR / module, f"module '{module}'")

    def _lesson_dir(self, module: str, lesson: str) -> Path:
        _require_slug(lesson, "lesson")
        path = self._module_dir(module) / LESSONS_DIR / lesson
        return _existing_dir(path, f"lesson '{module}/{lesson}'")

    def _exercise_dir(self, module: str, lesson: str, exercise: str) -> Path:
        _require_slug(exercise, "exercise")
        path = self._lesson_dir(module, lesson) / EXERCISES_DIR / exercise
        return _existing_dir(path, f"exercise '{module}/{lesson}/{exercise}'")


def _require_slug(value: str, what: str) -> None:
    # Validating ids before touching the filesystem also rules out path traversal through ids.
    if not is_slug(value):
        raise InvalidInput(f"invalid {what} id: {value!r}")


def _existing_dir(path: Path, what: str) -> Path:
    if not path.is_dir():
        raise NotFound(f"{what} not found")
    return path


def _child_dirs(path: Path) -> tuple[str, ...]:
    if not path.is_dir():
        return ()
    return tuple(sorted(child.name for child in path.iterdir() if child.is_dir() and child.name != "__pycache__"))


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise ContentError(f"{path}: file not found")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ContentError(f"{path}: invalid YAML: {exc}") from exc


def _load[M: BaseModel](path: Path, model: type[M]) -> M:
    try:
        return model.model_validate(_read_yaml(path) or {})
    except ValidationError as exc:
        raise ContentError(f"{path}: {_describe(exc)}") from exc


def _load_with_id[M: Module | Lesson | Exercise](path: Path, model: type[M], expected_id: str) -> M:
    document = _load(path, model)
    if document.id != expected_id:
        raise ContentError(f"{path}: id '{document.id}' does not match its folder '{expected_id}'")
    return document


def _describe(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in exc.errors())
