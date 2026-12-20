"""`numeric`: estimates within a tolerance. The core of the roadmap's "compute first, measure later"."""

from __future__ import annotations

import math
import re
from typing import Any, ClassVar, Final

from pydantic import Field

from app.domain.errors import InvalidInput
from app.grading.quiz.base import Outcome, QuestionGrader, Spec

# A number, optionally followed by a unit we ignore ("3 GB", "16ms"). A comma is a decimal point.
_NUMBER: Final = re.compile(r"\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(?:[^\d\s.,+-].*)?")
# Absorbs binary-to-decimal noise so that an answer exactly on the tolerance boundary counts as correct.
_BOUNDARY_SLACK: Final = 1e-9


def parse_number(raw: object) -> float | None:
    """The learner's number, or None when it cannot be read (which grades as wrong, not as an error)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int | float):
        try:
            value = float(raw)  # JSON integers are unbounded; float() overflows past ~1.8e308
        except OverflowError:
            return None
        return value if math.isfinite(value) else None
    if not isinstance(raw, str):
        raise InvalidInput("answer must be a number or a string")
    match = _NUMBER.fullmatch(raw)
    if match is None:
        return None
    value = float(match[1].replace(",", "."))
    return value if math.isfinite(value) else None


class NumericSpec(Spec):
    answer: float
    tolerance_pct: float = Field(default=1.0, ge=0)
    tolerance_abs: float = Field(default=0.0, ge=0)
    unit: str | None = None


class NumericGrader(QuestionGrader[NumericSpec]):
    type: ClassVar[str] = "numeric"
    private_fields: ClassVar[frozenset[str]] = frozenset({"answer", "tolerance_pct", "tolerance_abs"})
    spec_model = NumericSpec

    def _check(self, spec: NumericSpec) -> tuple[str, ...]:
        if not math.isfinite(spec.answer):
            return ("answer must be finite",)
        if spec.answer == 0 and spec.tolerance_abs == 0:
            return ("answer is 0, so a percentage tolerance accepts only exactly 0; set tolerance_abs",)
        implicit_pct = "tolerance_abs" in spec.model_fields_set and "tolerance_pct" not in spec.model_fields_set
        pct_tolerance = abs(spec.answer) * spec.tolerance_pct / 100
        if implicit_pct and pct_tolerance > spec.tolerance_abs:
            # The larger tolerance wins, so the default 1% would silently override the author's tolerance_abs.
            return (
                f"tolerance_abs {spec.tolerance_abs:g} has no effect: the default 1% tolerance "
                f"(±{pct_tolerance:g}) is larger; set tolerance_pct explicitly (0 to use only tolerance_abs)",
            )
        return ()

    def _grade(self, question_id: str, spec: NumericSpec, answer: object) -> Outcome:
        value = parse_number(answer)
        tolerance = max(spec.tolerance_abs, abs(spec.answer) * spec.tolerance_pct / 100)
        slack = _BOUNDARY_SLACK * max(1.0, abs(spec.answer))
        correct = value is not None and abs(value - spec.answer) <= tolerance + slack
        reveal: dict[str, Any] = {"value": spec.answer, "unit": spec.unit}
        return Outcome(correct, reveal)
