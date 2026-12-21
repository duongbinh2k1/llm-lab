"""Benchmarking that survives noise: interleaved measurement, quantile intervals, speedup with error bars."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import numpy as np
from scipy import stats  # noqa: F401  # stats.binom.ppf

Interval = tuple[float, float, float]  # (estimate, low, high)


def check_level(level: float) -> None:
    """Raise ValueError unless 0 < level < 1."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")


def as_times(samples: object, name: str) -> np.ndarray:
    """A 1-D float64 copy of positive, finite durations; ValueError otherwise."""
    times = np.array(samples, dtype=np.float64)
    if times.ndim != 1 or times.size < 2:
        raise ValueError(f"{name} must be 1-D with at least 2 durations")
    if not (np.isfinite(times).all() and (times > 0).all()):
        raise ValueError(f"{name} must hold positive, finite durations")
    return times


def measure(
    fns: Mapping[str, Callable[[], object]],
    rounds: int,
    warmup: int = 1,
    seed: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, np.ndarray]:
    """Time every function once per round, in a fresh random order each round, after untimed warmup calls.

    Warmup runs `warmup` passes, each calling every function once in the mapping's order (a, b, a, b, ...). Round r calls the functions in the order
    rng.permutation(len(fns)) (rng = np.random.default_rng(seed), one permutation per round) and records
    clock() after the call minus clock() before it. Returns one array of `rounds` durations per name.
    """
    raise NotImplementedError


def quantile_ci(samples: object, q: float, level: float = 0.95) -> Interval:
    """The q-quantile (np.quantile) with a distribution-free interval from order statistics.

    With B ~ Binomial(n, q), the 1-based ranks are low = binom.ppf((1 - level) / 2) and
    high = binom.ppf((1 + level) / 2) + 1; the interval is (sorted[low - 1], sorted[high - 1]) and covers the
    true quantile with probability at least `level`. ValueError when low < 1 or high > n: too few samples.
    """
    raise NotImplementedError


def speedup_ci(
    baseline: object, candidate: object, n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> Interval:
    """median(baseline) / median(candidate), above 1 when the candidate is faster, with a percentile bootstrap.

    rng = np.random.default_rng(seed) draws the baseline resamples first, rng.integers(0, nb, size=(n_boot, nb)),
    then the candidate ones, rng.integers(0, nc, size=(n_boot, nc)); the interval is the (1 - level) / 2 and
    (1 + level) / 2 quantiles of the n_boot ratios of medians.
    """
    raise NotImplementedError


def is_regression(
    baseline: object,
    candidate: object,
    threshold: float = 0.05,
    level: float = 0.95,
    n_boot: int = 10_000,
    seed: int = 0,
) -> bool:
    """True only when the candidate is slower by more than `threshold` with confidence: the lower bound of the
    interval for median(candidate) / median(baseline), from speedup_ci(candidate, baseline, ...), exceeds
    1 + threshold."""
    raise NotImplementedError
