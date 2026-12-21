"""Benchmarking that survives noise: interleaved measurement, quantile intervals, speedup with error bars."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import numpy as np
from scipy import stats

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
    if not fns:
        raise ValueError("fns must not be empty")
    if rounds < 1 or warmup < 0:
        raise ValueError("need rounds >= 1 and warmup >= 0")
    names = list(fns)
    for _ in range(warmup):
        for name in names:
            fns[name]()
    durations = {name: np.empty(rounds) for name in names}
    rng = np.random.default_rng(seed)
    for r in range(rounds):
        for i in rng.permutation(len(names)):
            name = names[i]
            start = clock()
            fns[name]()
            durations[name][r] = clock() - start
    return durations


def quantile_ci(samples: object, q: float, level: float = 0.95) -> Interval:
    """The q-quantile (np.quantile) with a distribution-free interval from order statistics.

    With B ~ Binomial(n, q), the 1-based ranks are low = binom.ppf((1 - level) / 2) and
    high = binom.ppf((1 + level) / 2) + 1; the interval is (sorted[low - 1], sorted[high - 1]) and covers the
    true quantile with probability at least `level`. ValueError when low < 1 or high > n: too few samples.
    """
    check_level(level)
    if not 0.0 < q < 1.0:
        raise ValueError(f"q must be in (0, 1), got {q}")
    x = np.sort(as_times(samples, "samples"))
    n = x.size
    low = int(stats.binom.ppf((1 - level) / 2, n, q))
    high = int(stats.binom.ppf((1 + level) / 2, n, q)) + 1
    if low < 1 or high > n:
        raise ValueError(f"{n} samples are too few for a {level:.0%} interval on the {q} quantile")
    return float(np.quantile(x, q)), float(x[low - 1]), float(x[high - 1])


def speedup_ci(
    baseline: object, candidate: object, n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> Interval:
    """median(baseline) / median(candidate), above 1 when the candidate is faster, with a percentile bootstrap.

    rng = np.random.default_rng(seed) draws the baseline resamples first, rng.integers(0, nb, size=(n_boot, nb)),
    then the candidate ones, rng.integers(0, nc, size=(n_boot, nc)); the interval is the (1 - level) / 2 and
    (1 + level) / 2 quantiles of the n_boot ratios of medians.
    """
    check_level(level)
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    base = as_times(baseline, "baseline")
    cand = as_times(candidate, "candidate")
    rng = np.random.default_rng(seed)
    base_medians = np.median(base[rng.integers(0, base.size, size=(n_boot, base.size))], axis=1)
    cand_medians = np.median(cand[rng.integers(0, cand.size, size=(n_boot, cand.size))], axis=1)
    low, high = np.quantile(base_medians / cand_medians, [(1 - level) / 2, (1 + level) / 2])
    return float(np.median(base) / np.median(cand)), float(low), float(high)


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
    if threshold < 0:
        raise ValueError("threshold must not be negative")
    _, low, _ = speedup_ci(candidate, baseline, n_boot=n_boot, level=level, seed=seed)
    return low > 1 + threshold
