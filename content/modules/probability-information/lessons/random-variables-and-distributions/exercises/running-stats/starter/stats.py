"""Streaming mean and variance (Welford), merging partial results (Chan et al.), and a CLT confidence interval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RunningStats:
    """Count, mean and sum of squared deviations from the mean (m2) of the values seen so far."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values: np.ndarray) -> RunningStats:
        """Return the statistics after also seeing every value in the (any-shape) array."""
        raise NotImplementedError

    def merge(self, other: RunningStats) -> RunningStats:
        """Combine the statistics of two disjoint sets of values, as if they had been seen together."""
        raise NotImplementedError

    def variance(self, ddof: int = 0) -> float:
        """Population variance (ddof=0) or sample variance (ddof=1)."""
        raise NotImplementedError


def mean_confidence_interval(values: np.ndarray, z: float = 1.96) -> tuple[float, float]:
    """Approximate interval for the true mean: sample mean ± z · s / √n, with s the sample standard deviation."""
    raise NotImplementedError
