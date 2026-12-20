"""The completion rule and dashboard, through the services (no HTTP)."""

from __future__ import annotations

import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from app.container import Container
from app.domain.errors import NotFound
from app.services.exercises import ExerciseEvaluator
from tests.conftest import SOLUTION, FakeClock

M, L = "sample", "basics"
CORRECT_ANSWERS: dict[str, object] = {
    "pick-one": 0,
    "pick-many": [1, 3],
    "estimate": "1024 B",
    "name-it": "mqa",
    "what-prints": "1\n2",
}


def complete_lesson(lab: Container) -> None:
    services = lab.services
    services.learning.mark_read(M, L)
    for question, answer in CORRECT_ANSWERS.items():
        assert services.quiz.answer(M, L, question, answer).correct, question
    lesson = services.learning.lesson(M, L)
    for question in lesson.questions:
        if question.type == "ordering":
            ids = {item["text"]: item["id"] for item in question.data["items"]}
            services.quiz.answer(M, L, question.id, [ids[t] for t in ("tokenize", "prefill", "decode")])
        if question.type == "matching":
            left = {item["text"]: item["id"] for item in question.data["left"]}
            right = {item["text"]: item["id"] for item in question.data["right"]}
            pairs = {"MHA": "all heads", "MQA": "one head", "GQA": "groups"}
            services.quiz.answer(M, L, question.id, {left[k]: right[v] for k, v in pairs.items()})
    assert services.exercises.check(M, L, "add", SOLUTION).passed


def test_lesson_starts_not_started(container: Container) -> None:
    lesson = container.services.learning.lesson(M, L)
    assert (lesson.status, lesson.progress.done, lesson.progress.total) == (
        "not_started",
        0,
        9,
    )  # read + 7 quiz + 1 exercise


def test_lesson_is_done_only_when_everything_is_done(container: Container) -> None:
    container.services.learning.mark_read(M, L)
    assert container.services.learning.lesson(M, L).status == "in_progress"
    complete_lesson(container)
    lesson = container.services.learning.lesson(M, L)
    assert (lesson.status, lesson.progress.percent) == ("done", 100)


def test_a_failed_attempt_already_counts_as_in_progress(container: Container) -> None:
    assert not container.services.quiz.answer(M, L, "pick-one", 2).correct
    assert container.services.learning.lesson(M, L).status == "in_progress"


def test_unlisted_lesson_folder_is_unreachable(container: Container, content_dir: Path) -> None:
    shutil.copytree(content_dir / "modules/sample/lessons/basics", content_dir / "modules/sample/lessons/draft")
    lesson_yaml = content_dir / "modules/sample/lessons/draft/lesson.yaml"
    lesson_yaml.write_text(lesson_yaml.read_text().replace("id: basics", "id: draft"))
    services = container.services
    attempts: list[Callable[[], object]] = [
        lambda: services.learning.lesson(M, "draft"),
        lambda: services.learning.mark_read(M, "draft"),
        lambda: services.quiz.answer(M, "draft", "pick-one", 0),
        lambda: services.exercises.hint(M, "draft", "add", 0),
        lambda: services.journal.save_note(M, "draft", "text"),
    ]
    for attempt in attempts:
        with pytest.raises(NotFound):
            attempt()
    assert services.learning.dashboard().progress.done == 0


def test_wrong_answer_after_success_keeps_progress(container: Container) -> None:
    quiz = container.services.quiz
    quiz.answer(M, L, "pick-one", 0)
    result = quiz.answer(M, L, "pick-one", 2)
    assert (result.correct, result.attempts) == (False, 2)
    assert container.services.learning.lesson(M, L).questions[0].state.passed


def test_new_question_demotes_a_done_lesson(container: Container, content_dir: Path) -> None:
    complete_lesson(container)
    quiz = content_dir / "modules/sample/lessons/basics/quiz.yaml"
    quiz.write_text(
        quiz.read_text()
        + "  - id: added-later\n    type: single\n    prompt: New?\n"
        + '    options: ["yes", "no"]\n    answer: 0\n    explanation: New.\n'
    )
    assert container.services.learning.lesson(M, L).status == "in_progress"


def test_roadmap_statuses(container: Container) -> None:
    roadmap = container.services.learning.roadmap()
    (phase,) = roadmap.phases
    assert [s.status for s in phase.sections] == ["not_started", "outline"]
    complete_lesson(container)
    assert container.services.learning.roadmap().phases[0].sections[0].status == "done"


def test_dashboard_resume_next_up_and_streak(container: Container, clock: FakeClock) -> None:
    learning = container.services.learning
    empty = learning.dashboard()
    assert (empty.resume, empty.streak, len(empty.activity)) == (None, 0, 14)
    assert empty.next_up is not None
    assert empty.next_up.lesson_id == L

    container.services.quiz.answer(M, L, "pick-one", 1)
    clock.advance(days=1)
    learning.mark_read(M, L)
    dashboard = learning.dashboard()
    assert dashboard.resume is not None
    assert dashboard.resume.lesson_id == L
    assert dashboard.streak == 2
    assert dashboard.activity[-1].count == 1


def test_milestones_count_on_dashboard(container: Container) -> None:
    container.services.journal.set_milestone(M, 1, done=True)
    assert container.services.learning.dashboard().milestones.done == 1
    assert [m.done for m in container.services.learning.module(M).milestones] == [False, True]


def test_concurrent_runs_are_bounded(container: Container) -> None:
    """With max_concurrent_runs=1 two overlapping scratch runs must not overlap in time."""
    evaluator = ExerciseEvaluator(container.content, container.runners, container.settings.runs_dir, 30, 1)
    code = "import time; print(time.time()); time.sleep(0.5); print(time.time())"
    spans: list[tuple[float, float]] = []

    def run() -> None:
        start, end = map(float, evaluator.scratch("python", code).stdout.split())
        spans.append((start, end))

    threads = [threading.Thread(target=run) for _ in range(2)]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    first, second = sorted(spans)
    assert second[0] >= first[1]
    assert time.monotonic() - started >= 1.0
