"""Checks the whole content tree the way docs/10-testing-quality.md describes.

Wrong learning content is worse than none, so content is verified like code: structure, references,
questions, and, most valuable of all, every exercise is executed (starter must FAIL, solution must PASS).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

from app.content.directives import find_directives
from app.content.repository import ContentRepository
from app.domain.content import Exercise, Lesson, Module, Question, Roadmap
from app.domain.errors import LabError
from app.domain.execution import CheckReport
from app.grading.quiz.registry import GraderRegistry
from app.services.exercises import ExerciseEvaluator

Level = Literal["error", "warning", "note"]
SOLUTION_RUNS: Final = 3
MIN_TEST_CASES: Final = 2
_CHOICE_TYPES: Final = frozenset({"single", "multi"})


@dataclass(frozen=True)
class Issue:
    level: Level
    where: str
    message: str


@dataclass(frozen=True)
class VerifyOptions:
    run_exercises: bool = True
    gpu_available: bool = False
    known_widgets: frozenset[str] | None = None  # None: the frontend is absent, widget names cannot be checked
    runner_names: frozenset[str] = field(default_factory=frozenset)
    gpu_runner_names: frozenset[str] = field(default_factory=frozenset)


class ContentVerifier:
    def __init__(
        self,
        content: ContentRepository,
        graders: GraderRegistry,
        evaluator: ExerciseEvaluator,
        options: VerifyOptions,
    ) -> None:
        self._content = content
        self._graders = graders
        self._evaluator = evaluator
        self._options = options

    def verify(self) -> tuple[Issue, ...]:
        try:
            roadmap = self._content.roadmap()
        except LabError as exc:
            return (Issue("error", "roadmap.yaml", str(exc)),)
        return (*self._roadmap(roadmap), *self._modules(roadmap))

    # --- roadmap ---------------------------------------------------------------

    def _roadmap(self, roadmap: Roadmap) -> Iterator[Issue]:
        yield from _duplicates((p.id for p in roadmap.phases), "roadmap.yaml", "phase id")
        sections = roadmap.sections()
        yield from _duplicates((s.id for s in sections), "roadmap.yaml", "section id")
        yield from _duplicates((s.module for s in sections if s.module), "roadmap.yaml", "module (one section each)")
        existing = set(self._content.module_dirs())
        for section in sections:
            if section.module and section.module not in existing:
                yield Issue("error", f"roadmap.yaml#{section.id}", f"module '{section.module}' does not exist")

    # --- modules ---------------------------------------------------------------

    def _modules(self, roadmap: Roadmap) -> Iterator[Issue]:
        section_of = {s.module: s.id for s in roadmap.sections() if s.module}
        modules: dict[str, Module] = {}
        for module_id in self._content.module_dirs():
            where = f"modules/{module_id}"
            try:
                module = self._content.module(module_id)
            except LabError as exc:
                yield Issue("error", where, str(exc))
                continue
            modules[module_id] = module
            if module_id not in section_of:
                yield Issue("warning", where, "not referenced by any section in roadmap.yaml")
            elif section_of[module_id] != module.section:
                yield Issue(
                    "error", where, f"section '{module.section}' but roadmap maps it to '{section_of[module_id]}'"
                )
            yield from self._lessons(module)
        yield from _prerequisite_issues(modules)

    def _lessons(self, module: Module) -> Iterator[Issue]:
        where = f"modules/{module.id}"
        yield from _duplicates(module.lessons, where, "lesson")
        yield from _listing_issues(module.lessons, self._content.lesson_dirs(module.id), where, "lesson")
        for lesson_id in dict.fromkeys(module.lessons):
            try:
                lesson = self._content.lesson(module.id, lesson_id)
                questions = self._content.questions(module.id, lesson_id)
                theory = self._content.theory(module.id, lesson_id)
            except LabError as exc:
                yield Issue("error", f"{where}/lessons/{lesson_id}", str(exc))
                continue
            yield from self._lesson(module.id, lesson, questions, theory)

    # --- lessons ---------------------------------------------------------------

    def _lesson(self, module: str, lesson: Lesson, questions: tuple[Question, ...], theory: str) -> Iterator[Issue]:
        where = f"modules/{module}/lessons/{lesson.id}"
        yield from _duplicates((q.id for q in questions), f"{where}/quiz.yaml", "question id")
        yield from _duplicates(lesson.exercises, where, "exercise")
        yield from _listing_issues(lesson.exercises, self._content.exercise_dirs(module, lesson.id), where, "exercise")
        if not questions:
            yield Issue("error", where, "a lesson needs at least one question")
        elif len({q.type for q in questions}) == 1:
            yield Issue("warning", where, "uses a single question type; mix at least three")
        for question in questions:
            yield from self._question(f"{where}/quiz.yaml#{question.id}", question)
        yield from self._directives(where, theory, questions, lesson)
        for exercise_id in dict.fromkeys(lesson.exercises):
            yield from self._exercise(module, lesson.id, exercise_id)

    def _question(self, where: str, question: Question) -> Iterator[Issue]:
        if question.type not in self._graders.types():
            yield Issue("error", where, f"unknown question type '{question.type}'")
            return
        for problem in self._graders.get(question.type).validate(question):
            yield Issue("error", where, problem)

    def _directives(self, where: str, theory: str, questions: tuple[Question, ...], lesson: Lesson) -> Iterator[Issue]:
        targets = {"question": {q.id for q in questions}, "exercise": set(lesson.exercises)}
        widgets = self._options.known_widgets
        unchecked_widgets = False
        for directive in find_directives(theory):
            at = f"{where}/theory.md:{directive.line}"
            if directive.error:
                yield Issue("error", at, directive.error)
            if directive.kind == "widget":
                if widgets is None:
                    unchecked_widgets = True
                elif directive.target not in widgets:
                    yield Issue("error", at, f"unknown widget '{directive.target}'")
            elif directive.target not in targets[directive.kind]:
                yield Issue("error", at, f"{directive.kind} '{directive.target}' does not exist in this lesson")
        if unchecked_widgets:
            yield Issue("warning", f"{where}/theory.md", "widget names not checked: frontend widgets folder not found")

    # --- exercises -------------------------------------------------------------

    def _exercise(self, module: str, lesson: str, exercise_id: str) -> Iterator[Issue]:
        where = f"modules/{module}/lessons/{lesson}/exercises/{exercise_id}"
        try:
            exercise = self._content.exercise(module, lesson, exercise_id)
            parts = {p: self._content.exercise_files(module, lesson, exercise_id, p) for p in ("starter", "tests")}
            solution = self._content.exercise_files(module, lesson, exercise_id, "solution")
        except LabError as exc:
            yield Issue("error", where, str(exc))
            return
        structural = list(self._exercise_structure(where, exercise, parts["starter"], parts["tests"], solution))
        yield from structural
        if any(issue.level == "error" for issue in structural) or not self._options.run_exercises:
            return
        if exercise.requires_gpu and not self._options.gpu_available:
            yield Issue("warning", where, "requires a GPU; execution skipped")
            return
        yield from self._execution(where, (module, lesson, exercise_id), solution)
        if exercise.kind == "benchmark":
            yield Issue("note", where, "benchmark: confirm by review that tests compare against a same-run baseline")

    def _exercise_structure(
        self,
        where: str,
        exercise: Exercise,
        starter: Mapping[str, str],
        tests: Mapping[str, str],
        solution: Mapping[str, str],
    ) -> Iterator[Issue]:
        if exercise.runner not in self._options.runner_names:
            yield Issue("error", where, f"unknown runner '{exercise.runner}'")
        if exercise.runner in self._options.gpu_runner_names and not exercise.requires_gpu:
            yield Issue("error", where, f"runner '{exercise.runner}' needs a GPU: set `requires_gpu: true`")
        for name in dict.fromkeys((*exercise.files, exercise.entry_file)):
            if name not in starter:
                yield Issue("error", where, f"starter/ is missing '{name}'")
        if not tests:
            yield Issue("error", where, "tests/ is empty")
        if exercise.test_entry and exercise.test_entry.removeprefix("tests/") not in tests:
            yield Issue("error", where, f"test_entry '{exercise.test_entry}' not found under tests/")
        extra = sorted(set(solution) - set(exercise.files))
        if extra:
            yield Issue("error", where, f"solution/ has files not listed in `files`: {', '.join(extra)}")
        if not solution:
            yield Issue("error", where, "solution/ is empty")

    def _execution(self, where: str, key: tuple[str, str, str], solution: Mapping[str, str]) -> Iterator[Issue]:
        try:
            starter_report = self._evaluator.check(*key, {})
            if starter_report.passed:
                yield Issue("error", where, "starter already passes the tests; the exercise is meaningless")
            for run in range(1, SOLUTION_RUNS + 1):
                report = self._evaluator.check(*key, solution)
                if not report.passed:
                    yield Issue("error", where, f"solution failed on run {run}: {_failure_summary(report)}")
                    return
            if len(report.tests) < MIN_TEST_CASES:
                yield Issue("error", where, f"only {len(report.tests)} test case(s); write at least {MIN_TEST_CASES}")
        except LabError as exc:
            yield Issue("error", where, f"could not run: {exc}")


def _failure_summary(report: CheckReport) -> str:
    if report.build_error:
        return f"build error: {report.build_error.strip()[:300]}"
    failed = [f"{t.name}: {t.message[:200]}" for t in report.tests if not t.passed]
    if failed:
        return "; ".join(failed)
    if report.process and report.process.timed_out:
        return "timed out"
    tail = (report.process.stdout + report.process.stderr).strip()[-300:] if report.process else ""
    return f"no test results ({tail})" if tail else "no test results"


def _duplicates(values: Iterable[str], where: str, what: str) -> Iterator[Issue]:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            yield Issue("error", where, f"duplicate {what}: '{value}'")
        seen.add(value)


def _listing_issues(listed: tuple[str, ...], on_disk: tuple[str, ...], where: str, what: str) -> Iterator[Issue]:
    for missing in sorted(set(listed) - set(on_disk)):
        yield Issue("error", where, f"{what} '{missing}' is listed but its folder does not exist")
    for orphan in sorted(set(on_disk) - set(listed)):
        yield Issue("warning", where, f"{what} folder '{orphan}' is not listed and will not be shown")


def _prerequisite_issues(modules: Mapping[str, Module]) -> Iterator[Issue]:
    for module in modules.values():
        for prerequisite in module.prerequisites:
            if prerequisite not in modules:
                yield Issue("error", f"modules/{module.id}", f"prerequisite '{prerequisite}' does not exist")
    cycle = _find_cycle({m.id: tuple(p for p in m.prerequisites if p in modules) for m in modules.values()})
    if cycle:
        yield Issue("error", "modules", f"prerequisite cycle: {' -> '.join(cycle)}")


def _find_cycle(graph: Mapping[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    visiting: list[str] = []
    done: set[str] = set()

    def visit(node: str) -> tuple[str, ...] | None:
        if node in visiting:
            return (*visiting[visiting.index(node) :], node)
        if node in done:
            return None
        visiting.append(node)
        for neighbour in graph.get(node, ()):
            cycle = visit(neighbour)
            if cycle:
                return cycle
        visiting.pop()
        done.add(node)
        return None

    return next((cycle for node in graph if (cycle := visit(node))), None)
