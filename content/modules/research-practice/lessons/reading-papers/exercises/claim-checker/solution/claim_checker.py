"""Check the printed numbers of a paper against each other, with exact fractions."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import comb

PRINTED_NUMBER = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?")


@dataclass(frozen=True)
class Interval:
    """Every value from `low` to `high`, both ends included."""

    low: Fraction
    high: Fraction

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"empty interval: {self.low} > {self.high}")


@dataclass(frozen=True)
class SpeedupRow:
    """One row of a speed table, as printed: the time of the method and the speedup claimed for it."""

    name: str
    time: str
    speedup: str


@dataclass(frozen=True)
class Arm:
    """One line of an ablation table: the level of every factor, and the printed score."""

    settings: Mapping[str, str]
    score: str


@dataclass(frozen=True)
class Effect:
    """What one change does while every other factor stays at `context`."""

    context: dict[str, str]
    change: Interval


def exact(value: int | Fraction) -> Interval:
    """A number known without rounding, such as a count."""
    return Interval(Fraction(value), Fraction(value))


def printed_interval(text: str) -> Interval:
    """The values that a printed decimal can stand for.

    The number was rounded at its last printed digit, so the true value lies within half a unit of that digit, both
    ends included: "7.00" gives [6.995, 7.005] and "7" gives [6.5, 7.5]. ValueError unless `text` is an optional
    sign, digits, and optionally a point followed by digits, with nothing else around it.
    """
    if PRINTED_NUMBER.fullmatch(text) is None:
        raise ValueError(f"not a printed decimal: {text!r}")
    decimals = len(text.partition(".")[2])
    half_unit = Fraction(1, 2 * 10**decimals)
    value = Fraction(text)
    return Interval(value - half_unit, value + half_unit)


def quotient(numerator: Interval, denominator: Interval) -> Interval:
    """The smallest interval holding x / y for every x in `numerator` and y in `denominator`.

    `numerator` may be negative or contain 0. ValueError unless the whole of `denominator` is positive.
    """
    if denominator.low <= 0:
        raise ValueError("the denominator must be positive")
    corners = [x / y for x in (numerator.low, numerator.high) for y in (denominator.low, denominator.high)]
    return Interval(min(corners), max(corners))


def common_part(intervals: Sequence[Interval]) -> Interval | None:
    """The values that lie in every interval, or None when there are none. ValueError for an empty sequence.

    Two intervals that only touch share one value.
    """
    if not intervals:
        raise ValueError("no intervals")
    low = max(interval.low for interval in intervals)
    high = min(interval.high for interval in intervals)
    return Interval(low, high) if low <= high else None


def contradicted_speedups(baseline_time: str, rows: Sequence[SpeedupRow]) -> list[str]:
    """Names of the rows whose printed speedup no rounding can reconcile with baseline time / time, in order.

    The speedup is read as that ratio of the two printed times; the rows are contradicted under that reading.
    """
    baseline = printed_interval(baseline_time)
    return [
        row.name
        for row in rows
        if common_part([quotient(baseline, printed_interval(row.time)), printed_interval(row.speedup)]) is None
    ]


def suspects(estimates: Mapping[str, Interval]) -> list[str]:
    """Which of several estimates of ONE quantity may be the wrong one, in the order of `estimates`.

    - All of them share a value: nothing to suspect, an empty list.
    - Otherwise a name is suspect when the remaining estimates share a value once it is left out.
    - When leaving out one estimate is never enough, every name is suspect.
    ValueError for fewer than two estimates.
    """
    if len(estimates) < 2:
        raise ValueError("need at least two estimates")
    if common_part(list(estimates.values())) is not None:
        return []
    single = [
        name
        for name in estimates
        if common_part([interval for other, interval in estimates.items() if other != name]) is not None
    ]
    return single or list(estimates)


def possible_counts(percent: str, total: int) -> list[int]:
    """Every count k from 0 to `total` for which 100 k / total can be printed as `percent`, increasing.

    ValueError when `total` is not positive.
    """
    if total < 1:
        raise ValueError("total must be positive")
    printed = printed_interval(percent)
    return [count for count in range(total + 1) if printed.low <= Fraction(100 * count, total) <= printed.high]


def mcnemar_p(only_a: int, only_b: int) -> Fraction:
    """Exact two-sided McNemar p-value: twice the smaller binomial tail with probability 1/2, at most 1.

    `only_a` items were solved by A alone and `only_b` by B alone. Without any such item the p-value is 1.
    ValueError for a negative count.
    """
    if only_a < 0 or only_b < 0:
        raise ValueError("counts must not be negative")
    discordant = only_a + only_b
    tail = sum(comb(discordant, i) for i in range(min(only_a, only_b) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**discordant))


def paired_p_range(correct_a: int, correct_b: int, total: int) -> tuple[Fraction, Fraction]:
    """Smallest and largest McNemar p-value over every overlap that the two counts allow.

    A solved `correct_a` and B `correct_b` of the same `total` items, but the paper does not say which ones.
    ValueError unless both counts lie in 0..total and `total` is positive.
    """
    if total < 1 or not (0 <= correct_a <= total and 0 <= correct_b <= total):
        raise ValueError("counts must lie in 0..total, and total must be positive")
    fewest = max(0, correct_a - correct_b)
    most = min(correct_a, total - correct_b)
    values = [mcnemar_p(only_a, only_a - correct_a + correct_b) for only_a in range(fewest, most + 1)]
    return min(values), max(values)


def isolated_effects(arms: Sequence[Arm], factor: str, before: str, after: str) -> list[Effect]:
    """The change of score when `factor` goes from `before` to `after` and nothing else changes.

    One Effect for each arm with `factor` at `before` that has a partner with the same level of every other factor
    and `factor` at `after`, in the order of the `before` arms. `context` holds the other factors; `change` is every
    possible value of (score after - score before). An empty list means that the table does not isolate this change.
    ValueError when the arms do not all have the same factors, `factor` is not one of them, two arms have the same
    settings, or `before` equals `after`.
    """
    if before == after:
        raise ValueError("before and after are the same level")
    if any(factor not in arm.settings or set(arm.settings) != set(arms[0].settings) for arm in arms):
        raise ValueError("every arm must state the same factors, including the one asked for")
    scores = {frozenset(arm.settings.items()): printed_interval(arm.score) for arm in arms}
    if len(scores) != len(arms):
        raise ValueError("two arms have the same settings")
    effects = []
    for arm in arms:
        partner = scores.get(frozenset({**arm.settings, factor: after}.items()))
        if arm.settings[factor] != before or partner is None:
            continue
        old = printed_interval(arm.score)
        context = {name: level for name, level in arm.settings.items() if name != factor}
        effects.append(Effect(context, Interval(partner.low - old.high, partner.high - old.low)))
    return effects


def main() -> None:
    """Table 1 of arXiv 2302.01318v1 (speculative sampling with Chinchilla 70B)."""
    rows = [
        SpeedupRow("XSum, nucleus", "7.52", "1.92"),
        SpeedupRow("XSum, greedy", "7.00", "2.01"),
        SpeedupRow("HumanEval, nucleus", "5.73", "2.46"),
    ]
    baseline = printed_interval("14.1")
    for row in rows:
        derived = quotient(baseline, printed_interval(row.time))
        print(f"{row.name}: printed {row.speedup}, derived {float(derived.low):.3f} to {float(derived.high):.3f}")
    print("contradicted:", contradicted_speedups("14.1", rows))
    counts = [possible_counts(percent, 164) for percent in ("45.1", "47.0")]
    print("solved problems out of 164:", counts)
    low, high = paired_p_range(counts[0][0], counts[1][0], 164)
    print(f"McNemar p-value between {float(low):.3f} and {float(high):.3f}")


if __name__ == "__main__":
    main()
