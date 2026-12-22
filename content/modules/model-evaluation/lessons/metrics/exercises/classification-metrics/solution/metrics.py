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
    t, p = np.array(y_true), np.array(y_pred)
    if n_classes < 2 or t.ndim != 1 or t.shape != p.shape or t.size == 0:
        raise ValueError("need n_classes >= 2 and two 1-D label arrays of the same non-zero length")
    if not (np.issubdtype(t.dtype, np.integer) and np.issubdtype(p.dtype, np.integer)):
        raise ValueError("labels must be integers")
    if min(t.min(), p.min()) < 0 or max(t.max(), p.max()) >= n_classes:
        raise ValueError(f"labels must lie in [0, {n_classes})")
    flat = np.bincount(t * n_classes + p, minlength=n_classes * n_classes)
    return flat.reshape(n_classes, n_classes).astype(np.int64)


def precision_recall_f1(cm: object, average: str | None = "macro") -> PRF:
    """Precision, recall and F1 from a confusion matrix. Per class c: P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R),
    each 0 when its denominator is 0. average: None (per-class arrays), "macro" (plain mean of the per-class values,
    F1 included), "weighted" (mean weighted by each class's true count), "micro" (P, R, F1 from the summed TP, FP, FN).
    ValueError for an unknown average or a matrix that is not square, non-negative and non-empty.
    """
    m = np.array(cm, dtype=np.float64)
    if average not in AVERAGES:
        raise ValueError(f"average must be one of {AVERAGES}, got {average!r}")
    if m.ndim != 2 or m.shape[0] != m.shape[1] or (m < 0).any() or m.sum() == 0:
        raise ValueError("need a non-empty square matrix of non-negative counts")
    tp = np.diag(m)
    predicted, actual = m.sum(axis=0), m.sum(axis=1)
    if average == "micro":
        p = float(_safe_ratio(tp.sum(), predicted.sum()))
        r = float(_safe_ratio(tp.sum(), actual.sum()))
        return PRF(p, r, float(_safe_ratio(2 * p * r, p + r)))
    precision, recall = _safe_ratio(tp, predicted), _safe_ratio(tp, actual)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    if average is None:
        return PRF(precision, recall, f1)
    weights = np.full(m.shape[0], 1.0 / m.shape[0]) if average == "macro" else actual / actual.sum()
    return PRF(float(weights @ precision), float(weights @ recall), float(weights @ f1))


def average_ranks(values: object) -> np.ndarray:
    """1-based ranks of values in ascending order; tied values share the mean of the ranks they occupy."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="stable")
    sorted_v = v[order]
    starts = np.flatnonzero(np.r_[True, sorted_v[1:] != sorted_v[:-1]])
    ends = np.r_[starts[1:], v.size]
    mean_rank = (starts + ends + 1) / 2.0  # mean of positions starts+1 .. ends
    ranks = np.empty(v.size)
    ranks[order] = np.repeat(mean_rank, ends - starts)
    return ranks


def roc_auc(y_true: object, scores: object) -> float:
    """P(score of a random positive > score of a random negative) + 0.5 P(tie), via average ranks (Mann-Whitney):
    (sum of positive ranks - n1 (n1 + 1) / 2) / (n1 n0). ValueError when either class is missing.
    """
    y, s = as_binary(y_true, scores)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("ROC AUC needs both classes")
    ranks = average_ranks(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _counts_at_thresholds(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct scores descending, with cumulative TP and FP when predicting positive for score >= threshold."""
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    last_of_run = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp = np.cumsum(y_sorted)[last_of_run]
    fp = np.cumsum(1 - y_sorted)[last_of_run]
    return s_sorted[last_of_run], tp, fp


def roc_curve(y_true: object, scores: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fpr, tpr, thresholds) with thresholds = [inf] + the distinct scores in descending order, predicting positive
    when score >= threshold. The first point is (0, 0), the last (1, 1). ValueError when either class is missing.
    """
    y, s = as_binary(y_true, scores)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("ROC curve needs both classes")
    thresholds, tp, fp = _counts_at_thresholds(y, s)
    return np.r_[0.0, fp / n0], np.r_[0.0, tp / n1], np.r_[np.inf, thresholds]


def average_precision(y_true: object, scores: object) -> float:
    """sum over thresholds t (distinct scores, descending) of (R_t - R_previous) * P_t, with R_0 = 0, P = TP / (TP +
    FP) and R = TP / positives at "score >= t". No interpolation. ValueError when there is no positive.
    """
    y, s = as_binary(y_true, scores)
    positives = int(y.sum())
    if positives == 0:
        raise ValueError("average precision needs at least one positive")
    _, tp, fp = _counts_at_thresholds(y, s)
    recall = tp / positives
    precision = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def calibration_report(y_true: object, prob: object, n_bins: int = 15) -> CalibrationReport:
    """Equal-width bins on [0, 1]: bin = min(floor(p * n_bins), n_bins - 1). ECE = sum over non-empty bins of
    (count / n) * |mean label - mean probability|. ValueError for n_bins < 1 or a probability outside [0, 1].
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y, p = as_probabilities(y_true, prob)
    bins = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    sum_y = np.bincount(bins, weights=y, minlength=n_bins)
    sum_p = np.bincount(bins, weights=p, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        accuracy = np.where(counts > 0, sum_y / counts, np.nan)
        confidence = np.where(counts > 0, sum_p / counts, np.nan)
    ece = float(np.sum(np.abs(sum_y - sum_p)) / y.size)  # = sum (count/n) |acc - conf|
    return CalibrationReport(ece, counts.astype(np.int64), accuracy, confidence)


def brier_score(y_true: object, prob: object) -> float:
    """mean((p - y)²)."""
    y, p = as_probabilities(y_true, prob)
    return float(np.mean((p - y) ** 2))


def log_loss(y_true: object, prob: object) -> float:
    """-mean(y log p + (1 - y) log(1 - p)) with p clipped to [LOG_EPS, 1 - LOG_EPS]."""
    y, p = as_probabilities(y_true, prob)
    p = np.clip(p, LOG_EPS, 1 - LOG_EPS)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p))))


def cost_optimal_threshold(y_true: object, scores: object, cost_fp: float, cost_fn: float) -> tuple[float, float]:
    """(threshold, total cost) minimizing cost_fp * FP + cost_fn * FN when predicting positive for score >= threshold.
    Candidates: every distinct score and inf (nothing positive). Ties go to the largest threshold. ValueError for a
    negative or non-finite cost.
    """
    y, s = as_binary(y_true, scores)
    if not (np.isfinite(cost_fp) and np.isfinite(cost_fn)) or cost_fp < 0 or cost_fn < 0:
        raise ValueError("costs must be finite and >= 0")
    thresholds, tp, fp = _counts_at_thresholds(y, s)
    thresholds = np.r_[np.inf, thresholds]
    fp = np.r_[0, fp]
    fn = int(y.sum()) - np.r_[0, tp]
    cost = cost_fp * fp + cost_fn * fn
    best = int(np.argmin(cost))  # thresholds are descending, so the first minimum is the largest threshold
    return float(thresholds[best]), float(cost[best])


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples of which c are correct: 1 - C(n - c, k) / C(n, k), computed as
    1 - prod_{i = n-c+1}^{n} (1 - k / i) (1.0 when n - c < k). ValueError unless 0 <= c <= n and 1 <= k <= n.
    """
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    i = np.arange(n - c + 1, n + 1, dtype=np.float64)
    return float(1.0 - np.prod(1.0 - k / i))
