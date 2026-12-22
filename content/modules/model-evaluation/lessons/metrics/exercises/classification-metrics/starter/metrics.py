"""Classification and calibration metrics computed exactly: confusion matrix, precision/recall/F1 averages, ROC AUC with
ties, average precision, calibration error, proper scoring rules, a cost-optimal threshold, and unbiased pass@k."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AVERAGES = ("micro", "macro", "weighted", None)
LOG_EPS = 1e-15  # probabilities are clipped to [LOG_EPS, 1 - LOG_EPS] inside log_loss


@dataclass(frozen=True)
class PRF:
    precision: float | np.ndarray  # arrays of shape (K,) when average is None
    recall: float | np.ndarray
    f1: float | np.ndarray


@dataclass(frozen=True)
class CalibrationReport:
    ece: float
    counts: np.ndarray  # rows per bin, shape (n_bins,)
    accuracy: np.ndarray  # mean label per bin, NaN for an empty bin
    confidence: np.ndarray  # mean probability per bin, NaN for an empty bin


def as_binary(y_true: object, scores: object) -> tuple[np.ndarray, np.ndarray]:
    """Int64 labels in {0, 1} and float64 finite scores of the same non-zero length (copies); ValueError otherwise."""
    y = np.array(y_true)
    s = np.array(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or y.size == 0:
        raise ValueError(f"need two 1-D arrays of the same non-zero length, got {y.shape} and {s.shape}")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(s).all():
        raise ValueError("labels must be 0 or 1 and scores finite")
    return y.astype(np.int64), s


def as_probabilities(y_true: object, prob: object) -> tuple[np.ndarray, np.ndarray]:
    """as_binary plus a check that every probability lies in [0, 1]."""
    y, p = as_binary(y_true, prob)
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie in [0, 1]")
    return y, p


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def confusion_matrix(y_true: object, y_pred: object, n_classes: int) -> np.ndarray:
    """(K, K) int64 counts, rows = true class, columns = predicted class. ValueError for non-integer labels, labels
    outside [0, K), mismatched or empty inputs, or n_classes < 2.
    """
    raise NotImplementedError


def precision_recall_f1(cm: object, average: str | None = "macro") -> PRF:
    """Precision, recall and F1 from a confusion matrix. Per class c: P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R),
    each 0 when its denominator is 0. average: None (per-class arrays), "macro" (plain mean of the per-class values,
    F1 included), "weighted" (mean weighted by each class's true count), "micro" (P, R, F1 from the summed TP, FP, FN).
    ValueError for an unknown average or a matrix that is not square, non-negative and non-empty.
    """
    raise NotImplementedError


def average_ranks(values: object) -> np.ndarray:
    """1-based ranks of values in ascending order; tied values share the mean of the ranks they occupy."""
    raise NotImplementedError


def roc_auc(y_true: object, scores: object) -> float:
    """P(score of a random positive > score of a random negative) + 0.5 P(tie), via average ranks (Mann-Whitney):
    (sum of positive ranks - n1 (n1 + 1) / 2) / (n1 n0). ValueError when either class is missing.
    """
    raise NotImplementedError


def roc_curve(y_true: object, scores: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fpr, tpr, thresholds) with thresholds = [inf] + the distinct scores in descending order, predicting positive
    when score >= threshold. The first point is (0, 0), the last (1, 1). ValueError when either class is missing.
    """
    raise NotImplementedError


def average_precision(y_true: object, scores: object) -> float:
    """sum over thresholds t (distinct scores, descending) of (R_t - R_previous) * P_t, with R_0 = 0, P = TP / (TP +
    FP) and R = TP / positives at "score >= t". No interpolation. ValueError when there is no positive.
    """
    raise NotImplementedError


def calibration_report(y_true: object, prob: object, n_bins: int = 15) -> CalibrationReport:
    """Equal-width bins on [0, 1]: bin = min(floor(p * n_bins), n_bins - 1). ECE = sum over non-empty bins of
    (count / n) * |mean label - mean probability|. ValueError for n_bins < 1 or a probability outside [0, 1].
    """
    raise NotImplementedError


def brier_score(y_true: object, prob: object) -> float:
    """mean((p - y)²)."""
    raise NotImplementedError


def log_loss(y_true: object, prob: object) -> float:
    """-mean(y log p + (1 - y) log(1 - p)) with p clipped to [LOG_EPS, 1 - LOG_EPS]."""
    raise NotImplementedError


def cost_optimal_threshold(y_true: object, scores: object, cost_fp: float, cost_fn: float) -> tuple[float, float]:
    """(threshold, total cost) minimizing cost_fp * FP + cost_fn * FN when predicting positive for score >= threshold.
    Candidates: every distinct score and inf (nothing positive). Ties go to the largest threshold. ValueError for a
    negative or non-finite cost.
    """
    raise NotImplementedError


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples of which c are correct: 1 - C(n - c, k) / C(n, k), computed as
    1 - prod_{i = n-c+1}^{n} (1 - k / i) (1.0 when n - c < k). ValueError unless 0 <= c <= n and 1 <= k <= n.
    """
    raise NotImplementedError
