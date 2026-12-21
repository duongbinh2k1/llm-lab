"""Error bars for evaluation results: intervals for a proportion, a mean, clustered data, paired differences."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

Interval = tuple[float, float, float]  # (estimate, low, high)


def check_level(level: float) -> None:
    """Raise ValueError unless 0 < level < 1."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")


def as_vector(values: object, name: str, min_size: int) -> np.ndarray:
    """A 1-D float64 copy of values; ValueError if it is not 1-D, too short, or not finite."""
    array = np.array(values, dtype=np.float64)
    if array.ndim != 1 or array.size < min_size:
        raise ValueError(f"{name} must be 1-D with at least {min_size} values")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion successes / n."""
    check_level(level)
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("need n >= 1 and 0 <= successes <= n")
    z = stats.norm.ppf(0.5 + level / 2)
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / denominator
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def mean_ci(values: object, level: float = 0.95) -> Interval:
    """Mean with a Student t interval: mean ± t(n-1) * s / sqrt(n), s with ddof=1."""
    check_level(level)
    x = as_vector(values, "values", 2)
    mean = x.mean()
    half = stats.t.ppf(0.5 + level / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(mean), float(mean - half), float(mean + half)


def clustered_mean_ci(values: object, clusters: object, level: float = 0.95) -> Interval:
    """Mean of all values with a cluster-robust standard error and a normal interval.

    SE^2 = sum over clusters c of (sum_{i in c} (x_i - mean))^2 / n^2.
    """
    check_level(level)
    x = as_vector(values, "values", 2)
    labels = np.asarray(clusters)
    if labels.shape != x.shape:
        raise ValueError("clusters must have one label per value")
    _, cluster_index = np.unique(labels, return_inverse=True)
    mean = x.mean()
    residual_sums = np.bincount(cluster_index, weights=x - mean)  # one sum per cluster, no Python loop
    se = np.sqrt(np.sum(residual_sums**2)) / x.size
    half = stats.norm.ppf(0.5 + level / 2) * se
    return float(mean), float(mean - half), float(mean + half)


def paired_difference(a: object, b: object, level: float = 0.95) -> Interval:
    """Mean of b - a over paired items, with a t interval on the per-item differences."""
    first = as_vector(a, "a", 2)
    second = as_vector(b, "b", 2)
    if first.shape != second.shape:
        raise ValueError("a and b must pair up: same length")
    return mean_ci(second - first, level)


def bootstrap_ci(
    values: object,
    statistic: Callable[..., np.ndarray],
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval for statistic(values).

    statistic(sample_matrix, axis=1) must reduce each row, like np.mean or np.median. Resamples are
    rng.integers(0, n, size=(n_boot, n)) with rng = np.random.default_rng(seed); the interval is the
    (1 - level) / 2 and (1 + level) / 2 quantiles (np.quantile's default) of the n_boot statistics.
    """
    check_level(level)
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    x = as_vector(values, "values", 2)
    rng = np.random.default_rng(seed)
    resamples = x[rng.integers(0, x.size, size=(n_boot, x.size))]
    replicates = np.asarray(statistic(resamples, axis=1), dtype=np.float64)
    low, high = np.quantile(replicates, [(1 - level) / 2, (1 + level) / 2])
    estimate = float(np.asarray(statistic(x[np.newaxis, :], axis=1))[0])
    return estimate, float(low), float(high)
