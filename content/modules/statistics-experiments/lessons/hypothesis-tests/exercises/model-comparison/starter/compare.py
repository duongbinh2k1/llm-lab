"""Deciding whether two models differ: paired tests, multiple-comparison corrections, sample size."""

from __future__ import annotations

import math  # noqa: F401  # math.ceil

import numpy as np
from scipy import stats  # noqa: F401  # stats.binom.cdf, stats.norm.ppf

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
    raise NotImplementedError


def mcnemar_exact(a_correct: object, b_correct: object) -> tuple[int, int, float]:
    """Exact McNemar test on paired right/wrong outcomes: (only_a, only_b, two-sided p-value).

    Only discordant items carry information; under the null each is equally likely to favour either
    model, so min(only_a, only_b) follows Binomial(only_a + only_b, 1/2).
    """
    raise NotImplementedError


def holm(pvalues: object) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error rate), in the input order."""
    raise NotImplementedError


def benjamini_hochberg(pvalues: object) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate), in the input order."""
    raise NotImplementedError


def samples_needed(p_base: float, p_new: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Questions per model for a two-sided two-proportion z-test (independent samples) to reach power.

    n = (z_{1 - alpha/2} + z_{power})^2 * (p1 (1 - p1) + p2 (1 - p2)) / (p2 - p1)^2, rounded up.
    """
    raise NotImplementedError
