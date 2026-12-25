"""Plan and judge the reproduction of a published improvement. Scores are losses: lower is better."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from scipy import stats


class Verdict(Enum):
    SUPPORTED = "supported"
    TOO_SMALL = "too small"
    CONTRADICTED = "contradicted"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Estimate:
    """An improvement (baseline loss minus method loss, so positive is good) with its confidence interval."""

    improvement: float
    low: float
    high: float


@dataclass(frozen=True)
class Components:
    """Variance of one run's score, split by where it comes from."""

    init: float  # the seed that draws the initial weights
    order: float  # the seed that draws the training batches
    residual: float  # what neither seed explains alone


@dataclass(frozen=True)
class Plan:
    """Fixed before the first run that counts."""

    margin: float  # smallest improvement that still supports the claim
    runs: int  # seeds per arm
    level: float = 0.95


@dataclass(frozen=True)
class Report:
    verdict: Verdict
    estimate: Estimate | None  # None when a run failed
    failed_seeds: list[int]


def _check_fraction(name: str, value: float) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}")


def _check_spread(sd: float, runs: int) -> None:
    if not (math.isfinite(sd) and sd >= 0):
        raise ValueError(f"a standard deviation must be finite and not negative, got {sd}")
    if runs < 2:
        raise ValueError("a standard deviation needs at least two runs")


def welch_interval(
    baseline: tuple[float, float, int], method: tuple[float, float, int], level: float = 0.95
) -> Estimate:
    """Improvement of `method` over `baseline`, from a paper that prints (mean, sample standard deviation, runs).

    Welch's interval for independent runs with unequal variances. With v = sd^2 / runs for each arm, the standard
    error is sqrt(v1 + v2) and the degrees of freedom are (v1 + v2)^2 / (v1^2 / (runs1 - 1) + v2^2 / (runs2 - 1)).
    ValueError for fewer than two runs, a negative or infinite sd, two sds of 0, or `level` outside (0, 1).
    """
    _check_fraction("level", level)
    for _, sd, runs in (baseline, method):
        _check_spread(sd, runs)
    (mean_1, sd_1, runs_1), (mean_2, sd_2, runs_2) = baseline, method
    v_1, v_2 = sd_1**2 / runs_1, sd_2**2 / runs_2
    if v_1 + v_2 == 0:
        raise ValueError("no spread at all: the interval is undefined")
    freedom = (v_1 + v_2) ** 2 / (v_1**2 / (runs_1 - 1) + v_2**2 / (runs_2 - 1))
    half = float(stats.t.ppf((1 + level) / 2, freedom)) * math.sqrt(v_1 + v_2)
    improvement = mean_1 - mean_2
    return Estimate(improvement, improvement - half, improvement + half)


def paired_interval(baseline: Mapping[int, float], method: Mapping[int, float], level: float = 0.95) -> Estimate:
    """Mean improvement over seeds, with the t interval of the per-seed differences.

    Both mappings go from seed to loss, and a seed fixes the same initial weights and the same batches in both arms.
    ValueError when the seeds of the two arms differ, there are fewer than two, or `level` is outside (0, 1).
    """
    _check_fraction("level", level)
    if set(baseline) != set(method):
        raise ValueError("both arms must have run the same seeds")
    if len(baseline) < 2:
        raise ValueError("an interval needs at least two seeds")
    differences = np.array([baseline[seed] - method[seed] for seed in baseline])
    improvement = float(differences.mean())
    error = float(differences.std(ddof=1)) / math.sqrt(len(differences))
    half = float(stats.t.ppf((1 + level) / 2, len(differences) - 1)) * error
    return Estimate(improvement, improvement - half, improvement + half)


def variance_components(scores: NDArray[np.float64]) -> Components:
    """Split the variance of a grid of runs: `scores[i, j]` used initial weights i and batch order j.

    With I rows and J columns, let the mean squares be
      MS_init  = J * (sample variance of the row means),
      MS_order = I * (sample variance of the column means),
      MS_res   = sum of (score - row mean - column mean + grand mean)^2 / ((I - 1)(J - 1)).
    Their expectations are residual + J * init, residual + I * order, and residual. Solve for the three variances
    and replace a negative one by 0. ValueError unless the grid is two-dimensional with at least 2 rows and 2
    columns, and every score is finite.
    """
    grid = np.asarray(scores, dtype=np.float64)
    if grid.ndim != 2 or min(grid.shape) < 2:
        raise ValueError(f"need a grid with at least 2 rows and 2 columns, got shape {grid.shape}")
    if not np.isfinite(grid).all():
        raise ValueError("a failed run leaves the grid incomplete")
    inits, orders = grid.shape
    rows, columns = grid.mean(axis=1), grid.mean(axis=0)
    residuals = grid - rows[:, None] - columns[None, :] + grid.mean()
    ms_residual = float((residuals**2).sum()) / ((inits - 1) * (orders - 1))
    ms_init = orders * float(rows.var(ddof=1))
    ms_order = inits * float(columns.var(ddof=1))
    return Components(
        init=max(0.0, (ms_init - ms_residual) / orders),
        order=max(0.0, (ms_order - ms_residual) / inits),
        residual=ms_residual,
    )


def variance_of_mean(components: Components, runs: Sequence[tuple[int, int]]) -> float:
    """Variance of the mean score of `runs`, each given as (init seed, order seed).

    Runs that share a seed share that part of their noise: a seed used by a fraction w of the runs contributes
    w^2 times its variance. The residual belongs to the pair of seeds, so a pair that is run twice gives nothing new.
    ValueError when there is no run.
    """
    if not runs:
        raise ValueError("no runs")

    def concentration(keys: Sequence[object]) -> float:
        return sum((count / len(runs)) ** 2 for count in Counter(keys).values())

    return (
        components.init * concentration([init for init, _ in runs])
        + components.order * concentration([order for _, order in runs])
        + components.residual * concentration(list(runs))
    )


def sd_upper_bound(sd: float, runs: int, confidence: float = 0.8) -> float:
    """A value that the true standard deviation stays below with probability `confidence`, for normal scores.

    (runs - 1) sd^2 / sigma^2 follows a chi-square law with runs - 1 degrees of freedom, so the bound is
    sd * sqrt((runs - 1) / q), with q the (1 - confidence) quantile of that law.
    ValueError for fewer than two runs, a negative or infinite sd, or `confidence` outside (0, 1).
    """
    _check_fraction("confidence", confidence)
    _check_spread(sd, runs)
    return sd * math.sqrt((runs - 1) / float(stats.chi2.ppf(1 - confidence, runs - 1)))


def runs_needed(
    improvement: float, margin: float, sd: float, limit: int, level: float = 0.95, power: float = 0.8
) -> int | None:
    """Smallest number of seeds n, from 2 to `limit`, that should be enough to support the claim, or None.

    `sd` is the standard deviation of the per-seed differences. n is enough when
    (t(level) + t(power)) * sd / sqrt(n) <= improvement - margin, where t(level) is the (1 + level) / 2 quantile and
    t(power) the `power` quantile of Student's law with n - 1 degrees of freedom.
    ValueError when improvement <= margin (no number of runs helps), sd is negative or infinite, limit < 2, or level
    or power is outside (0, 1).
    """
    _check_fraction("level", level)
    _check_fraction("power", power)
    _check_spread(sd, runs=2)
    if limit < 2:
        raise ValueError("the limit must allow at least two seeds")
    room = improvement - margin
    if room <= 0:
        raise ValueError("the expected improvement must exceed the margin")
    for n in range(2, limit + 1):
        quantiles = float(stats.t.ppf((1 + level) / 2, n - 1) + stats.t.ppf(power, n - 1))
        if quantiles * sd / math.sqrt(n) <= room:
            return n
    return None


def judge(estimate: Estimate, margin: float) -> Verdict:
    """Compare the whole interval with 0 and with `margin`. ValueError unless `margin` is positive.

    SUPPORTED: every value is at least the margin. CONTRADICTED: every value is at most 0. TOO_SMALL: otherwise,
    every value is below the margin. INCONCLUSIVE: anything else.
    """
    if not margin > 0:
        raise ValueError("the margin must be positive")
    if estimate.low >= margin:
        return Verdict.SUPPORTED
    if estimate.high <= 0:
        return Verdict.CONTRADICTED
    if estimate.high < margin:
        return Verdict.TOO_SMALL
    return Verdict.INCONCLUSIVE


def evaluate(plan: Plan, baseline: Mapping[int, float], method: Mapping[int, float]) -> Report:
    """Judge the runs of a finished plan.

    A loss that is NaN or infinite is a failed run. With any failed run the verdict is INCONCLUSIVE, there is no
    estimate, and `failed_seeds` lists the seeds concerned, each once, increasing, whichever arm failed: the seeds that
    survived are a selected sample. ValueError, also when a run failed, if the two arms have different seeds or not
    exactly `plan.runs` of them: stopping early or adding runs after looking is another experiment.
    """
    if set(baseline) != set(method):
        raise ValueError("both arms must have run the same seeds")
    if len(baseline) != plan.runs:
        raise ValueError(f"the plan has {plan.runs} seeds, got {len(baseline)}")
    failed = sorted(seed for seed in baseline if not math.isfinite(baseline[seed] + method[seed]))
    if failed:
        return Report(Verdict.INCONCLUSIVE, None, failed)
    estimate = paired_interval(baseline, method, plan.level)
    return Report(judge(estimate, plan.margin), estimate, [])


def main() -> None:
    """The evidence printed in Table 1 of arXiv 2002.05202v1, then the plan of the lesson: 5 seeds or 15."""
    published = welch_interval((1.997, 0.005, 4), (1.944, 0.010, 4))
    print(f"ReLU to SwiGLU, 4 runs each: {published.improvement:.3f} ({published.low:.3f} to {published.high:.3f})")
    pilot_sd, pilot_runs = 0.0130, 3
    for sd in (pilot_sd, sd_upper_bound(pilot_sd, pilot_runs)):
        print(f"sd {sd:.3f}: {runs_needed(0.044, 0.022, sd, limit=100)} seeds")


if __name__ == "__main__":
    main()
