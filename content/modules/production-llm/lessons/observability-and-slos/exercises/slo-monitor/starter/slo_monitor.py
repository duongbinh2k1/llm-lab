"""Latency histograms, service level indicators and burn-rate alerts, computed from plain counters.

Times are seconds unless a name says minutes. Nothing here reads a clock or a network.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class Status(Enum):
    """How a request ended, as the server saw it."""

    OK = "ok"  # answered to the end
    INVALID = "invalid"  # malformed: the client's own mistake
    REJECTED = "rejected"  # valid, but turned away because the service was full
    FAILED = "failed"  # an error of ours, before or after the first token
    CANCELLED = "cancelled"  # the client went away


@dataclass(frozen=True)
class RequestRecord:
    """One finished request. `ttft_s` is None when no token was delivered; `duration_s` runs from arrival to end."""

    status: Status
    ttft_s: float | None
    duration_s: float


@dataclass(frozen=True)
class Histogram:
    """Cumulative buckets, as Prometheus stores them.

    `cumulative[i]` counts the observations <= `bounds[i]`. The last entry of `cumulative` belongs to the bucket
    +Inf and counts every observation, so `cumulative` is one longer than `bounds`.
    """

    bounds: tuple[float, ...]
    cumulative: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.bounds or self.bounds[0] <= 0 or not math.isfinite(self.bounds[-1]):
            raise ValueError("need at least one bound, all positive and finite")
        if any(low >= high for low, high in itertools.pairwise(self.bounds)):
            raise ValueError("bounds must be strictly increasing")
        if len(self.cumulative) != len(self.bounds) + 1:
            raise ValueError("need one count per bound and one for +Inf")
        if self.cumulative[0] < 0 or any(low > high for low, high in itertools.pairwise(self.cumulative)):
            raise ValueError("cumulative counts must be non-negative and must not decrease")

    @property
    def total(self) -> int:
        return self.cumulative[-1]


@dataclass(frozen=True)
class QuantileEstimate:
    """`value` is the interpolated quantile; the true one lies in (lower, upper]."""

    value: float
    lower: float
    upper: float


@dataclass(frozen=True)
class Events:
    """The valid events of one minute, and how many of them were bad."""

    total: int
    bad: int


@dataclass(frozen=True)
class Rule:
    """Fires while the burn rate exceeds `burn` over the long window and over the short one."""

    long_minutes: int
    short_minutes: int
    burn: float


def classify(record: RequestRecord, ttft_limit_s: float) -> bool | None:
    """True for a good event, False for a bad one, None for a request that does not count.

    INVALID never counts. REJECTED and FAILED are bad. OK and CANCELLED requests that got a first token are good
    when it came within the limit (equal is within) and bad otherwise. A request CANCELLED before its first token is
    bad when it had already waited longer than the limit, and does not count otherwise.
    ValueError for an OK request without a first token.
    """
    raise NotImplementedError


def observe(values: Sequence[float], bounds: Sequence[float]) -> Histogram:
    """The histogram of `values`. A value equal to a bound belongs to the bucket of that bound."""
    raise NotImplementedError


def increase(snapshots: Sequence[Histogram]) -> Histogram:
    """What one server observed between the first and the last snapshot of its counters, oldest first.

    Counters only grow, and start again from zero when the process restarts. If any bucket holds fewer observations
    than in the snapshot before (its own count, not the cumulative one), the server restarted in between: then every
    count of the newer snapshot is new.
    ValueError for fewer than two snapshots or for snapshots with different bounds.
    """
    raise NotImplementedError


def merge(histograms: Sequence[Histogram]) -> Histogram:
    """The histogram of all observations together. ValueError for no histograms or for different bounds."""
    raise NotImplementedError


def quantile(histogram: Histogram, q: float) -> QuantileEstimate | None:
    """The quantile `q` as Prometheus estimates it, with the bucket it fell into.

    The rank is q * total, and the bucket is the first one whose cumulative count reaches the rank. Inside the
    bucket the observations are taken as evenly spread, from the bound below (0 for the first bucket) to its own.
    In the +Inf bucket the value is the highest finite bound, and `upper` is infinite.
    None for an empty histogram. ValueError unless 0 < q <= 1.
    """
    raise NotImplementedError


def count_within(histogram: Histogram, limit: float) -> int:
    """How many observations are <= `limit`, exactly. ValueError when `limit` is not one of the bounds."""
    raise NotImplementedError


def burn_rate(total: int, bad: int, slo: float) -> float | None:
    """The share of bad events divided by the share the SLO allows, 1 - slo. None without events.

    ValueError unless 0 < slo < 1 and 0 <= bad <= total.
    """
    raise NotImplementedError


def budget_left(events: Sequence[Events], slo: float) -> float | None:
    """The share of the error budget not yet spent over `events`; negative when overspent. None without events."""
    raise NotImplementedError


def firing(events: Sequence[Events], rule: Rule, slo: float) -> list[bool]:
    """For every minute, whether the rule fires at its end.

    A window of w minutes holds the current minute and the w - 1 before it, or all minutes so far when there are
    fewer. The rule fires when the burn rate of the long window and that of the short window are both above
    `rule.burn` (equal does not fire). A window without events is not above anything.
    The work per minute does not depend on the length of the windows.
    """
    raise NotImplementedError


def main() -> None:
    """Two servers, one of them slow, then a short incident seen by a page rule."""
    bounds = (0.25, 0.5, 1.0, 2.5, 5.0)
    fast = observe([0.2] * 8100 + [0.4] * 855 + [0.9] * 45, bounds)
    slow = observe([0.4] * 50 + [2.0] * 40 + [4.0] * 10, bounds)
    for name, histogram in (("fast", fast), ("slow", slow), ("both", merge([fast, slow]))):
        p99 = quantile(histogram, 0.99)
        if p99 is not None:
            print(f"{name}: p99 about {p99.value:.2f} s, somewhere in ({p99.lower}, {p99.upper}]")

    slo = 0.999
    minutes = [Events(6000, 600 if 120 <= t < 150 else 0) for t in range(300)]
    fired = [t for t, on in enumerate(firing(minutes, Rule(60, 5, 14.4), slo)) if on]
    print(f"page from minute {fired[0]} to {fired[-1]}" if fired else "no page")
    print(f"budget left over these {len(minutes)} minutes: {budget_left(minutes, slo):.2f}")


if __name__ == "__main__":
    main()
