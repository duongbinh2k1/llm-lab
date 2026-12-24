"""Measuring a RAG system: where it fails, what its answers rest on, when it should abstain, and a noisy judge."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
Supports = Callable[[frozenset[int], str], bool]

Z95 = 1.959963984540054


# ------------------------------------------------------------------------------------------------ provided
@dataclass(frozen=True)
class Decomposition:
    """Accuracies of one generator on the same questions with three contexts, and what each stage costs."""

    retrieved: float
    gold: float
    closed_book: float
    hit_rate: float
    accuracy_on_hit: float
    accuracy_on_miss: float
    retrieval_loss: float
    generation_loss: float


@dataclass(frozen=True)
class Outcomes:
    """Shares of all questions; the five fields sum to 1. `supported`: the given context supports the answer."""

    abstained: float
    correct_supported: float
    correct_unsupported: float
    wrong_supported: float
    wrong_unsupported: float


@dataclass(frozen=True)
class Statement:
    """One sentence of an answer with the numbers of the passages it cites."""

    text: str
    citations: tuple[int, ...]


@dataclass(frozen=True)
class RiskCoverage:
    """Point i answers the questions with confidence >= thresholds[i]. Thresholds decrease, coverage increases."""

    thresholds: FloatArray
    coverage: FloatArray
    risk: FloatArray


@dataclass(frozen=True)
class Calibration:
    """How a judge did on `n_correct` answers that humans call correct and `n_wrong` that they call wrong."""

    n_correct: int
    n_wrong: int
    sensitivity: float
    specificity: float


@dataclass(frozen=True)
class CorrectedRate:
    """The rate the judge reports, the estimated true rate, and an interval for the true rate."""

    raw: float
    estimate: float
    low: float
    high: float


def _check_aligned(*arrays: npt.NDArray[np.generic]) -> int:
    """The common length of non-empty 1-D arrays; ValueError otherwise."""
    if any(a.ndim != 1 for a in arrays) or len({a.size for a in arrays}) != 1 or arrays[0].size == 0:
        raise ValueError("need non-empty 1-D arrays of one length")
    return arrays[0].size


# ------------------------------------------------------------------------------------------------ where it fails
def decompose(retrieved: BoolArray, gold: BoolArray, closed_book: BoolArray, hit: BoolArray) -> Decomposition:
    """Splits the errors of a pipeline. Each array says, per question, whether the answer was correct (or, for `hit`,
    whether the retrieved context held the evidence).

    `retrieval_loss` = accuracy with gold context - accuracy with retrieved context, `generation_loss` = 1 - accuracy
    with gold context, so retrieved + retrieval_loss + generation_loss = 1. The accuracies on hits and on misses are of
    the retrieved context, nan when there is no such question. ValueError unless `_check_aligned` accepts the arrays.
    """
    _check_aligned(retrieved, gold, closed_book, hit)
    with_retrieved, with_gold = float(retrieved.mean()), float(gold.mean())
    return Decomposition(
        retrieved=with_retrieved,
        gold=with_gold,
        closed_book=float(closed_book.mean()),
        hit_rate=float(hit.mean()),
        accuracy_on_hit=float(retrieved[hit].mean()) if hit.any() else float("nan"),
        accuracy_on_miss=float(retrieved[~hit].mean()) if not hit.all() else float("nan"),
        retrieval_loss=with_gold - with_retrieved,
        generation_loss=1.0 - with_gold,
    )


def outcome_shares(correct: BoolArray, supported: BoolArray, abstained: BoolArray) -> Outcomes:
    """The share of questions in each cell. An abstention counts only as `abstained`, whatever its other two flags.

    ValueError unless `_check_aligned` accepts the arrays.
    """
    _check_aligned(correct, supported, abstained)
    answered = ~abstained
    return Outcomes(
        abstained=float(abstained.mean()),
        correct_supported=float((answered & correct & supported).mean()),
        correct_unsupported=float((answered & correct & ~supported).mean()),
        wrong_supported=float((answered & ~correct & supported).mean()),
        wrong_unsupported=float((answered & ~correct & ~supported).mean()),
    )


def citation_scores(statements: Sequence[Statement], supports: Supports) -> tuple[float, float]:
    """(recall, precision) of the citations of one answer, as in ALCE (Gao et al., 2023).

    `supports(passages, text)` says whether a set of passages, read together, supports a text. A number cited twice in
    one statement counts once.
    Recall: the share of statements that have a citation and are supported by all their citations together.
    Precision: the share of citations that are relevant. A citation is relevant when its statement has recall 1 and it
    supports the statement alone, or the other citations of the statement no longer support it without this one.
    Precision is 0 when nothing is cited. `supports` is never called with an empty set: nothing supports a statement.
    ValueError when there are no statements.
    """
    if not statements:
        raise ValueError("an answer needs at least one statement")
    recalled, relevant, n_citations = 0, 0, 0
    for statement in statements:
        cited = frozenset(statement.citations)
        n_citations += len(cited)
        if not cited or not supports(cited, statement.text):
            continue
        recalled += 1
        for number in cited:
            alone, others = frozenset({number}), cited - {number}
            relevant += not others or supports(alone, statement.text) or not supports(others, statement.text)
    return recalled / len(statements), relevant / n_citations if n_citations else 0.0


# ------------------------------------------------------------------------------------------------ when to abstain
def risk_coverage(correct: BoolArray, confidence: FloatArray) -> RiskCoverage:
    """One point per distinct confidence, from the highest down.

    Coverage is the share of questions answered at that threshold, risk the share of wrong answers among them. Equal
    confidences cannot be separated by a threshold, so they enter together. ValueError unless `_check_aligned` accepts
    the arrays, or when a confidence is nan.
    """
    n = _check_aligned(correct, confidence)
    if np.isnan(confidence).any():
        raise ValueError("confidence must not be nan")
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    last = np.append(np.flatnonzero(ranked[1:] != ranked[:-1]), n - 1)
    answered = last + 1
    wrong = np.cumsum(~correct[order])[last]
    return RiskCoverage(ranked[last].astype(np.float64), answered / n, wrong / answered)


def area_under_risk(curve: RiskCoverage) -> float:
    """Sum over the points of risk times the coverage added by that point. Lower is better."""
    return float(np.sum(curve.risk * np.diff(curve.coverage, prepend=0.0)))


def pick_threshold(curve: RiskCoverage, max_risk: float) -> float | None:
    """The threshold with the largest coverage whose risk is at most `max_risk`, or None when no point qualifies.

    Risk is not monotonic, so a point that qualifies may come after points that do not.
    """
    allowed = np.flatnonzero(curve.risk <= max_risk)
    return float(curve.thresholds[allowed[-1]]) if allowed.size else None


# ------------------------------------------------------------------------------------------------ a noisy judge
def cohen_kappa(first: IntArray, second: IntArray) -> float:
    """(p_o - p_e) / (1 - p_e) for two raters' labels, any number of classes.

    p_o is the share of equal labels, p_e the sum over classes of the product of the two raters' shares. ValueError
    unless `_check_aligned` accepts the arrays, or when p_e = 1 (both raters use one and the same label throughout).
    """
    _check_aligned(first, second)
    classes = np.union1d(first, second)
    if classes.size == 1:
        raise ValueError("kappa is undefined when only one label is used")
    observed = float(np.mean(first == second))
    expected = float(sum(np.mean(first == c) * np.mean(second == c) for c in classes))
    return (observed - expected) / (1.0 - expected)


def calibrate_judge(judge: BoolArray, human: BoolArray) -> Calibration:
    """Sensitivity: the share of human-correct answers the judge accepts. Specificity: of human-wrong ones, rejects.

    ValueError unless `_check_aligned` accepts the arrays, or when the humans call every answer correct, or every one
    wrong.
    """
    _check_aligned(judge, human)
    if human.all() or not human.any():
        raise ValueError("calibration needs both correct and wrong answers")
    return Calibration(
        n_correct=int(human.sum()),
        n_wrong=int((~human).sum()),
        sensitivity=float(judge[human].mean()),
        specificity=float((~judge[~human]).mean()),
    )


def corrected_rate(n_accepted: int, n_judged: int, calibration: Calibration, z: float = Z95) -> CorrectedRate:
    """The Rogan-Gladen estimate of the true rate, with a delta-method interval that counts both samples.

    With p = n_accepted / n_judged, s = sensitivity, c = specificity and J = s + c - 1, the unclipped estimate is
    t = (p + c - 1) / J, and `estimate` is t clipped to [0, 1]. The variance is
    [p(1-p)/n_judged + e^2 s(1-s)/n_correct + (1-e)^2 c(1-c)/n_wrong] / J^2 with e = `estimate`. The interval is
    t -+ z sqrt(variance), each end clipped to [0, 1].
    ValueError unless n_judged >= 1 and 0 <= n_accepted <= n_judged, and when J <= 0: such a judge is no better than a
    coin and the formula has nothing to invert.
    """
    if n_judged < 1 or not 0 <= n_accepted <= n_judged:
        raise ValueError("need n_judged >= 1 and 0 <= n_accepted <= n_judged")
    s, c = calibration.sensitivity, calibration.specificity
    youden = s + c - 1.0
    if youden <= 0:
        raise ValueError("sensitivity + specificity must exceed 1")
    p = n_accepted / n_judged
    unclipped = (p + c - 1.0) / youden
    estimate = _clip(unclipped)
    judged = p * (1 - p) / n_judged
    calibrated = (
        estimate**2 * s * (1 - s) / calibration.n_correct + (1 - estimate) ** 2 * c * (1 - c) / calibration.n_wrong
    )
    half_width = z * float(np.sqrt(judged + calibrated)) / youden
    return CorrectedRate(p, estimate, _clip(unclipped - half_width), _clip(unclipped + half_width))


def _clip(rate: float) -> float:
    return min(1.0, max(0.0, rate))


def interval_coverage(
    true_rate: float, truth: Calibration, n_judged: int, repetitions: int, rng: np.random.Generator
) -> tuple[float, float]:
    """(coverage, unusable): how often `corrected_rate` holds the true rate, and how often it cannot be computed.

    `truth` gives the judge's real sensitivity and specificity and the calibration sizes. Each repetition draws, in this
    order, `rng.binomial(n_judged, p)` with p = true_rate * s + (1 - true_rate) * (1 - c), then
    `rng.binomial(n_correct, s)` and `rng.binomial(n_wrong, c)`, and uses the two observed shares as the calibration. A
    repetition where `corrected_rate` raises ValueError is unusable and does not cover. Both results are shares of all
    repetitions. ValueError when repetitions < 1.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    s, c, n1, n0 = truth.sensitivity, truth.specificity, truth.n_correct, truth.n_wrong
    accept_rate = true_rate * s + (1 - true_rate) * (1 - c)
    covered = unusable = 0
    for _ in range(repetitions):
        accepted = int(rng.binomial(n_judged, accept_rate))
        observed = Calibration(n1, n0, rng.binomial(n1, s) / n1, rng.binomial(n0, c) / n0)
        try:
            result = corrected_rate(accepted, n_judged, observed)
        except ValueError:
            unusable += 1
            continue
        covered += result.low <= true_rate <= result.high
    return covered / repetitions, unusable / repetitions


def main() -> None:
    rng = np.random.default_rng(0)
    calibration = Calibration(100, 100, 0.9, 0.8)
    result = corrected_rate(830, 1000, calibration)
    print(f"judge says {result.raw:.3f}, corrected {result.estimate:.3f} [{result.low:.3f}, {result.high:.3f}]")
    for s, c in ((0.9, 0.8), (0.6, 0.6), (0.52, 0.52)):
        coverage, unusable = interval_coverage(0.9, Calibration(100, 100, s, c), 1000, 2000, rng)
        print(f"sensitivity {s}, specificity {c}: coverage {coverage:.3f}, unusable {unusable:.3f}")


if __name__ == "__main__":
    main()
