"""Error bars for evaluation results: intervals for a proportion, a mean, clustered data, paired differences."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats  # noqa: F401  # stats.norm.ppf, stats.t.ppf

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
    raise NotImplementedError


def mean_ci(values: object, level: float = 0.95) -> Interval:
    """Mean with a Student t interval: mean ± t(n-1) * s / sqrt(n), s with ddof=1."""
    raise NotImplementedError


def clustered_mean_ci(values: object, clusters: object, level: float = 0.95) -> Interval:
    """Mean of all values with a cluster-robust standard error and a normal interval.

    SE^2 = sum over clusters c of (sum_{i in c} (x_i - mean))^2 / n^2.
    """
    raise NotImplementedError


def paired_difference(a: object, b: object, level: float = 0.95) -> Interval:
    """Mean of b - a over paired items, with a t interval on the per-item differences."""
    raise NotImplementedError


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
    raise NotImplementedError
