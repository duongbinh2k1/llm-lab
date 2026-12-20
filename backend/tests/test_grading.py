from __future__ import annotations

import json
from typing import Any

import pytest

from app.domain.content import Question
from app.domain.errors import ContentError, InvalidInput
from app.grading.quiz.arrangement import stable_shuffle
from app.grading.quiz.numeric import parse_number
from app.grading.quiz.registry import GraderRegistry, default_registry

REGISTRY = default_registry()

SAMPLES: dict[str, dict[str, Any]] = {
    "single": {"options": ["a", "b", "c"], "answer": 1},
    "multi": {"options": ["a", "b", "c"], "answer": [0, 2]},
    "numeric": {"answer": 12.5, "unit": "GB"},
    "text": {"answers": ["KV cache"], "regex": "kv[- ]?cache"},
    "code_output": {"code": "print(1)", "answers": ["1"]},
    "ordering": {"items": ["one", "two", "three", "four"]},
    "matching": {"pairs": [{"left": "a", "right": "1"}, {"left": "b", "right": "2"}, {"left": "c", "right": "3"}]},
}


def question(type_: str, qid: str = "q", **spec: Any) -> Question:
    return Question(id=qid, type=type_, prompt="p", explanation="e", spec=spec or SAMPLES[type_])


def grade(type_: str, given: object, /, **spec: Any) -> bool:
    q = question(type_, **spec)
    return REGISTRY.get(type_).grade(q, given).correct


class TestRegistry:
    def test_every_documented_type_is_registered(self) -> None:
        assert set(REGISTRY.types()) == set(SAMPLES)

    def test_unknown_type_is_a_content_error(self) -> None:
        with pytest.raises(ContentError):
            REGISTRY.get("essay")

    def test_duplicate_registration_is_rejected(self) -> None:
        grader = REGISTRY.get("single")
        with pytest.raises(ValueError, match="twice"):
            GraderRegistry([grader, grader])

    @pytest.mark.parametrize("type_", sorted(SAMPLES))
    def test_samples_are_valid(self, type_: str) -> None:
        assert REGISTRY.get(type_).validate(question(type_)) == ()

    @pytest.mark.parametrize("type_", REGISTRY.types())
    def test_public_view_never_leaks_answers(self, type_: str) -> None:
        grader = REGISTRY.get(type_)
        view = grader.public_view(question(type_))
        assert not set(view) & {"answer", "answers", "regex", "pairs"}
        # A private field may reappear only transformed (ordering shows its items shuffled, under opaque ids).
        assert all(view[name] != SAMPLES[type_][name] for name in set(view) & grader.private_fields)

    @pytest.mark.parametrize("type_", REGISTRY.types())
    def test_reveal_answer_is_graded_correct(self, type_: str) -> None:
        """The revealed answer must itself be accepted (round trip of the UI contract)."""
        grader = REGISTRY.get(type_)
        reveal = grader.grade(question(type_), _plausible_wrong(type_)).reveal
        answer = reveal["value"] if type_ == "numeric" else reveal
        assert grader.grade(question(type_), answer).correct


def _plausible_wrong(type_: str) -> object:
    return {"single": 0, "multi": [], "numeric": 0, "text": "", "code_output": "", "ordering": [], "matching": {}}[
        type_
    ]


class TestChoice:
    def test_single(self) -> None:
        assert grade("single", 1)
        assert not grade("single", 0)

    def test_single_rejects_bool_and_strings(self) -> None:
        for bad in (True, "1", None):
            with pytest.raises(InvalidInput):
                grade("single", bad)

    @pytest.mark.parametrize(("answer", "correct"), [([0, 2], True), ([2, 0], True), ([0], False), ([0, 1, 2], False)])
    def test_multi_needs_the_exact_set(self, answer: list[int], correct: bool) -> None:
        assert grade("multi", answer) is correct

    def test_validate_reports_bad_index_and_duplicate_options(self) -> None:
        problems = REGISTRY.get("single").validate(question("single", options=["a", "a"], answer=5))
        assert any("out of range" in p for p in problems)
        assert any("duplicates" in p for p in problems)


class TestNumeric:
    @pytest.mark.parametrize(
        ("raw", "value"),
        [(12, 12.0), ("12.5", 12.5), ("12,5", 12.5), ("1e3", 1000.0), ("3 GB", 3.0), (" -4.5ms", -4.5), ("abc", None),
         ("1,000", 1.0), ("", None), ("1.2.3", None), (float("nan"), None), (True, None)],
    )  # fmt: skip
    def test_parse(self, raw: object, value: float | None) -> None:
        assert parse_number(raw) == value

    def test_huge_json_integer_is_wrong_not_a_crash(self) -> None:
        assert parse_number(10**400) is None
        assert not grade("numeric", 10**400)

    def test_non_numeric_types_are_invalid_input(self) -> None:
        with pytest.raises(InvalidInput):
            parse_number([1])

    def test_default_tolerance_is_one_percent_inclusive(self) -> None:
        assert grade("numeric", 100.0, answer=100)
        assert grade("numeric", 101.0, answer=100)
        assert grade("numeric", 99.0, answer=100)
        assert not grade("numeric", 101.01, answer=100)

    def test_absolute_tolerance_wins_when_larger(self) -> None:
        assert grade("numeric", 0.4, answer=0, tolerance_abs=0.5)
        assert not grade("numeric", 0.6, answer=0, tolerance_abs=0.5)

    def test_unparsable_is_wrong_not_an_error(self) -> None:
        assert not grade("numeric", "abc")

    def test_exact_boundary_survives_float_rounding(self) -> None:
        # 0.4 - 0.3 is 0.10000000000000003 in binary floating point; the boundary must still count as inside.
        assert grade("numeric", "0.4", answer=0.3, tolerance_abs=0.1, tolerance_pct=0)
        assert not grade("numeric", "0.41", answer=0.3, tolerance_abs=0.1, tolerance_pct=0)

    def test_public_view_never_contains_the_answer_values(self) -> None:
        cases = {
            "numeric": {"answer": 98765.4321},
            "text": {"answers": ["zebra-secret"], "regex": "secret-pattern-x+"},
            "code_output": {"code": "print(1)", "answers": ["hidden-output-line"]},
        }
        for type_, spec in cases.items():
            dumped = json.dumps(REGISTRY.get(type_).public_view(question(type_, **spec)))
            for value in ("98765.4321", "zebra-secret", "secret-pattern", "hidden-output-line"):
                assert value not in dumped, f"{type_} leaks {value!r}: {dumped}"

    def test_absolute_tolerance_silently_overridden_by_default_pct_is_flagged(self) -> None:
        grader = REGISTRY.get("numeric")
        assert grader.validate(question("numeric", answer=1001.313, tolerance_abs=0.002))
        assert grader.validate(question("numeric", answer=1001.313, tolerance_abs=0.002, tolerance_pct=0)) == ()
        assert grader.validate(question("numeric", answer=0.5, tolerance_abs=0.1)) == ()  # abs is the larger one

    def test_zero_answer_without_absolute_tolerance_is_flagged(self) -> None:
        assert REGISTRY.get("numeric").validate(question("numeric", answer=0))


class TestText:
    @pytest.mark.parametrize("answer", ["KV cache", "  kv   CACHE ", "kv-cache"])
    def test_accepts_case_whitespace_and_regex(self, answer: str) -> None:
        assert grade("text", answer)

    def test_rejects_other_text(self) -> None:
        assert not grade("text", "attention")

    def test_bad_regex_is_reported(self) -> None:
        assert REGISTRY.get("text").validate(question("text", answers=["a"], regex="("))

    def test_code_output_ignores_trailing_whitespace_only(self) -> None:
        q = {"code": "x", "answers": ["1\n2"]}
        assert grade("code_output", "1  \n2\n\n", **q)
        assert not grade("code_output", "1 2", **q)
        assert not grade("code_output", " 1\n2", **q)


class TestArrangement:
    def test_ordering_round_trip(self) -> None:
        grader = REGISTRY.get("ordering")
        q = question("ordering")
        shown = grader.public_view(q)["items"]
        by_text = {item["text"]: item["id"] for item in shown}
        assert grader.grade(q, [by_text[t] for t in SAMPLES["ordering"]["items"]]).correct
        assert not grader.grade(q, [item["id"] for item in shown]).correct  # the shuffled order itself is wrong

    def test_matching_round_trip(self) -> None:
        grader = REGISTRY.get("matching")
        q = question("matching")
        view = grader.public_view(q)
        left = {item["text"]: item["id"] for item in view["left"]}
        right = {item["text"]: item["id"] for item in view["right"]}
        answer = {left[p["left"]]: right[p["right"]] for p in SAMPLES["matching"]["pairs"]}
        assert grader.grade(q, answer).correct
        assert not grader.grade(q, {**answer, left["a"]: right["2"]}).correct

    def test_shown_order_is_stable_and_never_the_correct_one(self) -> None:
        for size in range(2, 8):
            items = [str(i) for i in range(size)]
            for seed in ("a", "b", "c", "q1", "q2"):
                shuffled = stable_shuffle(items, seed)
                assert shuffled != items
                assert sorted(shuffled) == sorted(items)
                assert stable_shuffle(items, seed) == shuffled

    def test_ids_do_not_encode_positions(self) -> None:
        shown = REGISTRY.get("ordering").public_view(question("ordering"))["items"]
        assert all(not item["id"][1:].isdigit() for item in shown)

    def test_wrong_answer_shapes_are_invalid_input(self) -> None:
        with pytest.raises(InvalidInput):
            grade("ordering", "one,two")
        with pytest.raises(InvalidInput):
            grade("matching", [1, 2])

    def test_duplicates_are_reported(self) -> None:
        assert REGISTRY.get("ordering").validate(question("ordering", items=["a", "a"]))
