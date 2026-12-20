"""Running and checking exercises, hints, solutions and the free-form scratchpad."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from app.content.repository import ContentRepository
from app.domain.clock import Clock
from app.domain.content import Exercise
from app.domain.errors import InvalidInput, NotFound
from app.domain.execution import CheckReport, ProcessResult
from app.domain.refs import exercise_ref
from app.domain.views import CheckResult, HintView, SolutionView
from app.execution.base import RunOptions
from app.execution.registry import RunnerRegistry
from app.execution.workspace import FileLayer, workspace
from app.storage.repositories import ProgressRepository

TESTS_DIR: Final = "tests"
# Entry file name per language for the scratchpad. A new runner that supports scratch adds one line here.
_SCRATCH_FILES: Final[Mapping[str, str]] = {"python": "main.py", "cpp": "main.cpp"}


class ExerciseEvaluator:
    """Runs learner files against an exercise without recording anything (also used by verify_content)."""

    def __init__(
        self,
        content: ContentRepository,
        runners: RunnerRegistry,
        runs_dir: Path,
        default_timeout_s: float,
        max_concurrent_runs: int,
    ) -> None:
        self._content = content
        self._runners = runners
        self._runs_dir = runs_dir
        self._default_timeout_s = default_timeout_s
        # A double-clicked Check or a forgotten tab must not start dozens of compilers at once.
        self._slots = threading.BoundedSemaphore(max_concurrent_runs)

    def exercise(self, module: str, lesson: str, exercise_id: str) -> Exercise:
        """An exercise that the lesson actually lists; orphan folders are not reachable."""
        if exercise_id not in self._content.lesson(module, lesson).exercises:
            raise NotFound(f"exercise '{exercise_id}' is not part of {module}/{lesson}")
        return self._content.exercise(module, lesson, exercise_id)

    def run(self, module: str, lesson: str, exercise_id: str, files: FileLayer) -> ProcessResult:
        exercise, starter = self._load(module, lesson, exercise_id)
        with self._slots, workspace(self._runs_dir, [starter, _learner_layer(exercise, files)]) as workdir:
            return self._runners.get(exercise.runner).run(workdir, exercise.entry_file, self._options(exercise))

    def check(self, module: str, lesson: str, exercise_id: str, files: FileLayer) -> CheckReport:
        exercise, starter = self._load(module, lesson, exercise_id)
        tests = self._content.exercise_files(module, lesson, exercise_id, "tests")
        hidden = {f"{TESTS_DIR}/{name}": content for name, content in tests.items()}
        # Hidden tests are written LAST so learner files can never replace them (ADR-005).
        with self._slots, workspace(self._runs_dir, [starter, _learner_layer(exercise, files), hidden]) as workdir:
            return self._runners.get(exercise.runner).test(workdir, exercise.test_entry, self._options(exercise))

    def scratch(self, language: str, code: str) -> ProcessResult:
        entry = _SCRATCH_FILES.get(language)
        if entry is None:
            raise InvalidInput(f"unsupported language: {language!r}")
        with self._slots, workspace(self._runs_dir, [{entry: code}]) as workdir:
            return self._runners.get(language).run(workdir, entry, RunOptions(self._default_timeout_s))

    def _load(self, module: str, lesson: str, exercise_id: str) -> tuple[Exercise, FileLayer]:
        exercise = self.exercise(module, lesson, exercise_id)
        return exercise, self._content.exercise_files(module, lesson, exercise_id, "starter")

    def _options(self, exercise: Exercise) -> RunOptions:
        return RunOptions(timeout_s=exercise.timeout_s or self._default_timeout_s, flags=exercise.flags)


def _learner_layer(exercise: Exercise, files: FileLayer) -> FileLayer:
    """Only the files an exercise declares as editable may be overwritten."""
    forbidden = sorted(set(files) - set(exercise.files))
    if forbidden:
        raise InvalidInput(f"files not editable in this exercise: {', '.join(forbidden)}")
    return dict(files)


class ExerciseService:
    def __init__(
        self,
        content: ContentRepository,
        evaluator: ExerciseEvaluator,
        progress: ProgressRepository,
        clock: Clock,
    ) -> None:
        self._content = content
        self._evaluator = evaluator
        self._progress = progress
        self._clock = clock

    def run(self, module: str, lesson: str, exercise_id: str, files: FileLayer) -> ProcessResult:
        return self._evaluator.run(module, lesson, exercise_id, files)

    def check(self, module: str, lesson: str, exercise_id: str, files: FileLayer) -> CheckResult:
        report = self._evaluator.check(module, lesson, exercise_id, files)
        recorded = self._progress.record_attempt(
            exercise_ref(module, lesson, exercise_id), "exercise", passed=report.passed, at=self._clock()
        )
        return CheckResult(passed=report.passed, report=report, attempts=recorded.attempts)

    def hint(self, module: str, lesson: str, exercise_id: str, index: int) -> HintView:
        hints = self._evaluator.exercise(module, lesson, exercise_id).hints
        if not 0 <= index < len(hints):
            raise NotFound(f"hint {index} not found")
        return HintView(hint=hints[index])

    def solution(self, module: str, lesson: str, exercise_id: str) -> SolutionView:
        self._evaluator.exercise(module, lesson, exercise_id)
        return SolutionView(files=self._content.exercise_files(module, lesson, exercise_id, "solution"))

    def scratch(self, language: str, code: str) -> ProcessResult:
        return self._evaluator.scratch(language, code)
