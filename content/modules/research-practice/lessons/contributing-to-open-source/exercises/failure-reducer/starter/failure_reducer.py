"""Shrink a failing case and find the version that broke it, when the failure does not happen every time."""

from __future__ import annotations

import itertools
import math  # noqa: F401 (for repeats_needed and bisect_flaky)
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum


class Outcome(Enum):
    PASS = "pass"  # the program ran and the failure did not happen
    FAIL = "fail"  # the failure under study happened
    UNRESOLVED = "unresolved"  # something else went wrong: this run says nothing about the failure


type Trial[T] = Callable[[T], Outcome]


@dataclass(frozen=True)
class BisectResult:
    first_bad: str
    repeats: int  # trials that had to pass before a version was called good
    trials: int  # trials run in total


def _check_probability(name: str, value: float) -> None:
    if not 0 < value < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {value}")


def repeats_needed(failure_rate: float, miss: float) -> int:
    """Smallest number of trials after which a real failure has stayed hidden with probability at most `miss`.

    One trial of a broken version fails with probability `failure_rate`, independently of the others. A failure rate
    of 1 needs one trial. ValueError unless 0 < failure_rate <= 1 and 0 < miss < 1.
    """
    raise NotImplementedError


def highest_hidden_rate(passes: int, miss: float) -> float:
    """The largest failure rate that would still give `passes` passes in a row with probability `miss`.

    After that many passes and no failure, higher rates are ruled out at confidence 1 - miss. No pass at all rules
    out nothing: 1.0. ValueError for a negative count or a `miss` outside (0, 1).
    """
    raise NotImplementedError


def classify[T](run: Callable[[T], object], is_same_failure: Callable[[Exception], bool]) -> Trial[T]:
    """Turn a program into a trial that recognises only the failure under study.

    The trial calls `run(candidate)` once. Returning normally, with any value, is PASS. An exception that
    `is_same_failure` accepts is FAIL, any other Exception is UNRESOLVED. KeyboardInterrupt and the like go through.
    """

    raise NotImplementedError


def repeated[T](trial: Trial[T], repeats: int) -> Trial[T]:
    """A trial made of up to `repeats` trials of the same candidate.

    It stops at the first FAIL, which is proof, and returns FAIL. When no trial fails, it returns UNRESOLVED if any
    of them was unresolved, otherwise PASS. ValueError for `repeats` below 1, at once and not at the first call.
    """
    raise NotImplementedError


def _split[T](items: tuple[T, ...], parts: int) -> list[tuple[T, ...]]:
    """`parts` consecutive pieces whose sizes differ by at most one."""
    bounds = [len(items) * i // parts for i in range(parts + 1)]
    return [items[start:stop] for start, stop in itertools.pairwise(bounds)]


def ddmin[T](items: Sequence[T], trial: Trial[tuple[T, ...]]) -> tuple[T, ...]:
    """Reduce a failing sequence until no single item can be removed (Zeller and Hildebrandt, 2002).

    Start with the whole sequence cut into 2 pieces. With the current failing sequence cut into n consecutive pieces,
    whose sizes differ by at most one, and everything tried from left to right:
    1. a piece that FAILs on its own becomes the current sequence, and n goes back to 2;
    2. otherwise a complement (everything but one piece) that FAILs becomes the current sequence, and n becomes
       max(n - 1, 2);
    3. otherwise n doubles, up to one item per piece; when every piece already holds one item, stop.
    UNRESOLVED counts as "did not fail". Items keep their order. `items` itself is tried once, first; after that no
    candidate is tried twice, and the empty sequence is never tried, so one failing item is returned as it is.
    ValueError when `items` is empty or does not FAIL.
    """
    raise NotImplementedError


def bisect_flaky(
    versions: Sequence[str], fails_once: Callable[[str], bool], failure_rate: float, error: float
) -> BisectResult:
    """First bad version of a history whose oldest version is good and whose newest version is bad.

    `fails_once(version)` runs one trial. A bad version fails with probability at least `failure_rate`; a good one
    never does; every version from the first bad one on is bad.

    Both ends are checked before the search: the newest must fail and the oldest must not, otherwise ValueError. One
    failure is enough to call a version bad, and no further trial of it is run. A version is called good after
    `repeats` passes, where `repeats` is the smallest number that keeps the probability of any wrong step, over the
    two ends and the at most ceil(log2(n - 1)) versions between them, at or below `error` by the union bound.
    ValueError for fewer than two versions, or unless 0 < failure_rate <= 1 and 0 < error < 1.
    """
    raise NotImplementedError


def _history(seed: int) -> Callable[[str], bool]:
    """One trial of a simulated build: the failure enters at build-20 and shows up in 30 % of the trials."""
    rng = random.Random(seed)
    return lambda version: int(version.removeprefix("build-")) >= 20 and rng.random() < 0.3


def main() -> None:
    """1 000 searches over 34 builds, believing the failure rate to be 1 or 0.9 (too high) or the true 0.3."""
    versions = [f"build-{i}" for i in range(34)]
    for believed in (1.0, 0.9, 0.3):
        found: list[BisectResult] = []
        for seed in range(1000):
            try:
                result = bisect_flaky(versions, _history(seed), believed, error=0.05)
            except ValueError:  # the newest build passed all its trials
                continue
            found.append(result)
        wrong = sum(result.first_bad != "build-20" for result in found)
        print(
            f"believed rate {believed}, repeats {found[0].repeats}: "
            f"{1000 - len(found)} of 1000 searches stop at the newest build, "
            f"{wrong} of the other {len(found)} name a wrong build"
        )


if __name__ == "__main__":
    main()
