from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from app.domain.content import Exercise, Question, Quiz
from app.domain.execution import CheckReport, ProcessResult, TestCaseResult
from app.domain.refs import exercise_ref, is_slug, lesson_of, milestone_ref, note_ref, quiz_ref, read_ref
from app.domain.views import Progress
from app.services.activity import activity_window, current_streak

OK = ProcessResult(returncode=0, stdout="", stderr="", duration_ms=1, timed_out=False)


class TestRefs:
    def test_formats_match_the_documented_contract(self) -> None:
        assert read_ref("m", "l") == "read:m/l"
        assert quiz_ref("m", "l", "q") == "quiz:m/l/q"
        assert exercise_ref("m", "l", "e") == "exercise:m/l/e"
        assert milestone_ref("m", 0) == "m#0"
        assert note_ref("m", "l") == "m/l"

    @pytest.mark.parametrize("ref", ["read:m/l", "quiz:m/l/q", "exercise:m/l/e"])
    def test_lesson_of_finds_the_lesson(self, ref: str) -> None:
        assert lesson_of(ref) == ("m", "l")

    @pytest.mark.parametrize("ref", ["m#0", "m/l", "other:m/l"])
    def test_lesson_of_ignores_other_refs(self, ref: str) -> None:
        assert lesson_of(ref) is None

    @pytest.mark.parametrize(
        ("value", "valid"),
        [("abc-1_2", True), ("0x", True), ("-a", False), ("A", False), ("a/b", False), ("..", False)],
    )
    def test_slug_rule(self, value: str, valid: bool) -> None:
        assert is_slug(value) is valid


class TestContentModels:
    def test_question_splits_type_specific_fields_into_spec(self) -> None:
        question = Question.from_raw(
            {"id": "q", "type": "single", "prompt": "p", "explanation": "e", "options": ["a", "b"], "answer": 0}
        )
        assert question.spec == {"options": ["a", "b"], "answer": 0}

    def test_explanation_is_mandatory(self) -> None:
        with pytest.raises(ValidationError):
            Quiz.model_validate({"questions": [{"id": "q", "type": "single", "prompt": "p", "explanation": " "}]})

    def test_unknown_keys_are_authoring_errors(self) -> None:
        with pytest.raises(ValidationError):
            Exercise.model_validate(
                {"id": "e", "title": "t", "kind": "implement", "runner": "python", "instructions": "i",
                 "files": ["a.py"], "typo": 1}
            )  # fmt: skip

    def test_entry_defaults_to_first_file(self) -> None:
        exercise = Exercise.model_validate(
            {
                "id": "e",
                "title": "t",
                "kind": "debug",
                "runner": "python",
                "instructions": "i",
                "files": ["a.py", "b.py"],
            }
        )
        assert exercise.entry_file == "a.py"


class TestCheckReport:
    def test_no_tests_is_a_failure(self) -> None:
        assert not CheckReport.build((), OK).passed

    def test_all_passing_tests_pass(self) -> None:
        assert CheckReport.build((TestCaseResult(name="t", passed=True),), OK).passed

    def test_timeout_fails_even_if_tests_passed(self) -> None:
        timed_out = OK.model_copy(update={"timed_out": True})
        assert not CheckReport.build((TestCaseResult(name="t", passed=True),), timed_out).passed

    def test_build_error_fails(self) -> None:
        assert not CheckReport.build((), OK, build_error="boom").passed


class TestProgress:
    def test_percent_rounds_and_handles_empty(self) -> None:
        assert Progress.of(1, 3).percent == 33
        assert Progress.of(0, 0).percent == 0

    def test_addition(self) -> None:
        assert Progress.of(1, 2) + Progress.of(1, 2) == Progress.of(2, 4)


class TestStreak:
    TODAY = date(2027, 1, 1)

    def test_counts_back_from_today(self) -> None:
        assert current_streak({date(2027, 1, 1), date(2026, 12, 31), date(2026, 12, 30)}, self.TODAY) == 3

    def test_today_not_yet_active_keeps_yesterdays_streak(self) -> None:
        assert current_streak({date(2026, 12, 31), date(2026, 12, 30)}, self.TODAY) == 2

    def test_gap_breaks_the_streak(self) -> None:
        assert current_streak({date(2026, 12, 30)}, self.TODAY) == 0

    def test_activity_window_fills_missing_days(self) -> None:
        window = activity_window({date(2026, 12, 31): 4}, self.TODAY, 3)
        assert [(d.day, d.count) for d in window] == [
            (date(2026, 12, 30), 0),
            (date(2026, 12, 31), 4),
            (date(2027, 1, 1), 0),
        ]
