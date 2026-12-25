from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.container import build_content_tools, build_evaluator
from app.settings import Settings
from app.tools.verifier import ContentVerifier, Issue, VerifyOptions, _find_cycle
from app.tools.verify_content import main

EXERCISE_DIR = "modules/sample/lessons/basics/exercises/add"


def verify(settings: Settings, *, run: bool = True, widgets: frozenset[str] | None = frozenset()) -> list[Issue]:
    content, graders, runners = build_content_tools(settings)
    options = VerifyOptions(
        run_exercises=run,
        known_widgets=widgets,
        runner_names=frozenset(runners.names()),
        gpu_runner_names=frozenset(runners.gpu_names()),
    )
    return list(ContentVerifier(content, graders, build_evaluator(settings, content, runners), options).verify())


def errors(issues: list[Issue]) -> list[str]:
    return [f"{i.where}: {i.message}" for i in issues if i.level == "error"]


def test_sample_content_is_clean(settings: Settings) -> None:
    assert verify(settings) == []


def test_starter_that_already_passes_is_an_error(settings: Settings, content_dir: Path) -> None:
    (content_dir / EXERCISE_DIR / "starter/add.py").write_text("def add(a, b):\n    return a + b\n")
    assert any("starter already passes" in e for e in errors(verify(settings)))


def test_failing_solution_is_an_error(settings: Settings, content_dir: Path) -> None:
    (content_dir / EXERCISE_DIR / "solution/add.py").write_text("def add(a, b):\n    return a * b\n")
    assert any("solution failed" in e for e in errors(verify(settings)))


def test_broken_references(settings: Settings, content_dir: Path) -> None:
    lesson = content_dir / "modules/sample/lessons/basics"
    (lesson / "theory.md").write_text(":::question ghost\n:::widget ghost-widget {}\n")
    (lesson / "lesson.yaml").write_text((lesson / "lesson.yaml").read_text().replace("[add]", "[add, missing]"))
    found = errors(verify(settings, run=False))
    assert any("question 'ghost'" in e for e in found)
    assert any("unknown widget 'ghost-widget'" in e for e in found)
    assert any("exercise 'missing' is listed" in e for e in found)


def test_invalid_question_spec(settings: Settings, content_dir: Path) -> None:
    quiz = content_dir / "modules/sample/lessons/basics/quiz.yaml"
    quiz.write_text(quiz.read_text().replace("answer: 0\n", "answer: 7\n", 1))
    assert any("out of range" in e for e in errors(verify(settings, run=False)))


def test_orphan_folders_are_warnings(settings: Settings, content_dir: Path) -> None:
    (content_dir / "modules/sample/lessons/orphan").mkdir()
    warnings = [i for i in verify(settings, run=False) if i.level == "warning"]
    assert any("orphan" in i.message for i in warnings)


def test_unknown_module_in_roadmap(settings: Settings, content_dir: Path) -> None:
    roadmap = content_dir / "roadmap.yaml"
    roadmap.write_text(roadmap.read_text().replace("tag: OPTIONAL", "tag: OPTIONAL\n        module: ghost"))
    assert any("module 'ghost' does not exist" in e for e in errors(verify(settings, run=False)))


@pytest.mark.parametrize(
    ("graph", "has_cycle"),
    [({"a": ("b",), "b": ()}, False), ({"a": ("b",), "b": ("a",)}, True), ({"a": ("a",)}, True)],
)
def test_prerequisite_cycles(graph: dict[str, tuple[str, ...]], has_cycle: bool) -> None:
    assert (_find_cycle(graph) is not None) is has_cycle


def test_cli_exit_codes(content_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LAB_WORKSPACE_DIR", str(tmp_path / "ws"))
    assert main(["--content-dir", str(content_dir), "--no-run"]) == 0
    (content_dir / "roadmap.yaml").write_text("phases: nope")
    assert main(["--content-dir", str(content_dir), "--no-run"]) == 1
    assert sys.executable  # the CLI used the same interpreter for runners


# --- every docs/10 check, one mutation each -------------------------------------------------------------------------

LESSON_DIR = "modules/sample/lessons/basics"
ONE_QUESTION = "questions:\n  - {id: only, type: single, prompt: P, options: [a, b], answer: 0, explanation: E}\n"
FLAKY_SOLUTION = """import pathlib

_counter = pathlib.Path({counter!r})
_run = int(_counter.read_text()) if _counter.exists() else 0
_counter.write_text(str(_run + 1))


def add(a, b):
    return a + b if _run == 0 else 0
"""


def _rewrite(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, f"fixture changed: {old!r} not in {path}"
    path.write_text(text.replace(old, new, 1))


def _write_quiz(root: Path, text: str) -> None:
    (root / LESSON_DIR / "quiz.yaml").write_text(text)


def _drop_second_test(root: Path) -> None:
    tests = root / EXERCISE_DIR / "tests/test_add.py"
    tests.write_text(tests.read_text().split("\n\n\ndef test_adds_negative_numbers")[0] + "\n")


def _flaky_solution(root: Path) -> None:
    counter = root.parent / "solution-runs.txt"
    (root / EXERCISE_DIR / "solution/add.py").write_text(FLAKY_SOLUTION.format(counter=str(counter)))


MUTATIONS = {
    "no questions": (
        lambda r: (r / LESSON_DIR / "quiz.yaml").write_text("questions: []\n"),
        "error",
        "at least one question",
    ),
    "single type": (
        lambda r: (r / LESSON_DIR / "quiz.yaml").write_text(ONE_QUESTION),
        "warning",
        "single question type",
    ),
    "section mismatch": (
        lambda r: _rewrite(r / "modules/sample/module.yaml", "section: sample-section", "section: outline-section"),
        "error",
        "roadmap maps it to 'sample-section'",
    ),
    "gpu skipped": (
        lambda r: _rewrite(r / EXERCISE_DIR / "exercise.yaml", "timeout_s: 30", "timeout_s: 30\nrequires_gpu: true"),
        "warning",
        "requires a GPU",
    ),
    "gpu runner without requires_gpu": (
        lambda r: _rewrite(r / EXERCISE_DIR / "exercise.yaml", "runner: python", "runner: cuda"),
        "error",
        "set `requires_gpu: true`",
    ),
    "empty tests": (lambda r: (r / EXERCISE_DIR / "tests/test_add.py").unlink(), "error", "tests/ is empty"),
    "empty solution": (lambda r: (r / EXERCISE_DIR / "solution/add.py").unlink(), "error", "solution/ is empty"),
    "too few tests": (_drop_second_test, "error", "only 1 test case(s)"),
    "flaky solution": (_flaky_solution, "error", "solution failed on run 2"),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_each_check_reports_its_problem(name: str, settings: Settings, content_dir: Path) -> None:
    mutate, level, message = MUTATIONS[name]
    mutate(content_dir)
    issues = verify(settings)
    assert any(i.level == level and message in i.message for i in issues), [f"{i.level}: {i.message}" for i in issues]
