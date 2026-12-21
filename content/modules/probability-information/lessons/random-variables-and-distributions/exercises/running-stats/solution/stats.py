"""Streaming mean and variance (Welford), merging partial results (Chan et al.), and a CLT confidence interval."""

from __future__ import annotations

import math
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
        batch = np.asarray(values, dtype=np.float64).ravel()
        if batch.size == 0:
            return self
        batch_mean = float(batch.mean())
        batch_m2 = float(np.square(batch - batch_mean).sum())  # deviations from the batch's own mean: no cancellation
        return self.merge(RunningStats(batch.size, batch_mean, batch_m2))

    def merge(self, other: RunningStats) -> RunningStats:
        """Combine the statistics of two disjoint sets of values, as if they had been seen together."""
        if other.count == 0:
            return self
        if self.count == 0:
            return other
        count = self.count + other.count
        delta = other.mean - self.mean
        mean = self.mean + delta * other.count / count
        m2 = self.m2 + other.m2 + delta * delta * self.count * other.count / count
        return RunningStats(count, mean, m2)

    def variance(self, ddof: int = 0) -> float:
        """Population variance (ddof=0) or sample variance (ddof=1)."""
        if ddof < 0:
            raise ValueError(f"ddof must be non-negative, got {ddof}")
        if self.count - ddof <= 0:
            raise ValueError(f"variance with ddof={ddof} needs more than {ddof} values, have {self.count}")
        return self.m2 / (self.count - ddof)


def mean_confidence_interval(values: np.ndarray, z: float = 1.96) -> tuple[float, float]:
    """Approximate interval for the true mean: sample mean ± z · s / √n, with s the sample standard deviation."""
    stats = RunningStats().update(values)
    if stats.count < 2:
        raise ValueError("a confidence interval needs at least two values")
    half_width = z * math.sqrt(stats.variance(ddof=1) / stats.count)
    return stats.mean - half_width, stats.mean + half_width
