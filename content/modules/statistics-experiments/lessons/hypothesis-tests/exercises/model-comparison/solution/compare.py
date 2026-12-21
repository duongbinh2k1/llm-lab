"""Deciding whether two models differ: paired tests, multiple-comparison corrections, sample size."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

TIE_TOLERANCE = 1e-12  # permuted means equal to the observed one, up to float rounding, count as extreme


def as_pair(a: object, b: object) -> tuple[np.ndarray, np.ndarray]:
    """Two 1-D float64 arrays of the same non-zero length; ValueError otherwise."""
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    if first.ndim != 1 or first.shape != second.shape or first.size == 0:
        raise ValueError("a and b must be 1-D, non-empty and of the same length")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("a and b must be finite")
    return first, second


def as_pvalues(pvalues: object) -> np.ndarray:
    """A 1-D float64 array of p-values in [0, 1]; ValueError otherwise."""
    p = np.asarray(pvalues, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.all((p >= 0) & (p <= 1)):  # NaN fails the comparisons too
        raise ValueError("pvalues must be a non-empty 1-D array of values in [0, 1]")
    return p


def paired_permutation_test(a: object, b: object, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for mean(b - a) == 0, by random sign flips of the per-item differences.

    signs = rng.choice((-1.0, 1.0), size=(n_perm, n)) with rng = np.random.default_rng(seed); a flip counts
    as extreme when |mean(signs * d)| >= |mean(d)| - TIE_TOLERANCE; p = (extreme + 1) / (n_perm + 1).
    """
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    first, second = as_pair(a, b)
    differences = second - first
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, differences.size))
    permuted = np.abs((signs * differences).mean(axis=1))
    extreme = int(np.count_nonzero(permuted >= observed - TIE_TOLERANCE))
    return (extreme + 1) / (n_perm + 1)


def mcnemar_exact(a_correct: object, b_correct: object) -> tuple[int, int, float]:
    """Exact McNemar test on paired right/wrong outcomes: (only_a, only_b, two-sided p-value).

    Only discordant items carry information; under the null each is equally likely to favour either
    model, so min(only_a, only_b) follows Binomial(only_a + only_b, 1/2).
    """
    first, second = as_pair(a_correct, b_correct)
    if not (np.isin(first, (0.0, 1.0)).all() and np.isin(second, (0.0, 1.0)).all()):
        raise ValueError("outcomes must be 0/1 or bool")
    only_a = int(np.count_nonzero((first == 1) & (second == 0)))
    only_b = int(np.count_nonzero((first == 0) & (second == 1)))
    discordant = only_a + only_b
    if discordant == 0:
        return only_a, only_b, 1.0
    p = min(1.0, 2.0 * float(stats.binom.cdf(min(only_a, only_b), discordant, 0.5)))
    return only_a, only_b, p


def holm(pvalues: object) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error rate), in the input order."""
    p = as_pvalues(pvalues)
    m = p.size
    order = np.argsort(p, kind="stable")
    stepped = (m - np.arange(m)) * p[order]
    adjusted = np.minimum(1.0, np.maximum.accumulate(stepped))  # adjusted values may not decrease
    result = np.empty(m)
    result[order] = adjusted
    return result


def benjamini_hochberg(pvalues: object) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate), in the input order."""
    p = as_pvalues(pvalues)
    m = p.size
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])  # step-up: running min from the top
    result = np.empty(m)
    result[order] = adjusted
    return result


def samples_needed(p_base: float, p_new: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Questions per model for a two-sided two-proportion z-test (independent samples) to reach power.

    n = (z_{1 - alpha/2} + z_{power})^2 * (p1 (1 - p1) + p2 (1 - p2)) / (p2 - p1)^2, rounded up.
    """
    for name, value in (("p_base", p_base), ("p_new", p_new), ("alpha", alpha), ("power", power)):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {value}")
    if p_base == p_new:
        raise ValueError("p_base and p_new must differ")
    z_sum = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    variance = p_base * (1 - p_base) + p_new * (1 - p_new)
    return math.ceil(z_sum**2 * variance / (p_new - p_base) ** 2)
