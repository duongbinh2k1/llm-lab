"""The decisions of a release: what a model version is, which one serves, who sees the new one, whether it may pass,
when to take it back, and whether the traffic has changed. No network: files are bytes, a request is a user id."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

# Changing any one of these changes what users get, so a version is all of them together.
REQUIRED_PARTS = ("weights", "config", "tokenizer", "chat_template", "generation", "runtime")

Decision = Literal["continue", "rollback", "promote"]


class ConflictError(Exception):
    """Somebody else moved the alias since the caller looked."""


@dataclass(frozen=True)
class ModelVersion:
    digest: str
    parts: Mapping[str, str]  # part name -> SHA-256 of its bytes
    lineage: Mapping[str, str]  # where it came from: run id, data version, parent version

    def __post_init__(self) -> None:
        """Provided. Keeps read-only copies, so nobody can change a version from outside."""
        object.__setattr__(self, "parts", MappingProxyType(dict(self.parts)))
        object.__setattr__(self, "lineage", MappingProxyType(dict(self.lineage)))


@dataclass(frozen=True)
class GateResult:
    difference: float  # accuracy of the new version minus that of the old one
    z: float
    p_value: float
    passed: bool


@dataclass(frozen=True)
class DriftResult:
    psi: float
    p_value: float
    alarm: bool


# ---------------------------------------------------------------- versions and aliases
def part_digests(parts: Mapping[str, bytes]) -> dict[str, str]:
    """Name -> SHA-256 (hex) of the bytes, in sorted order of name. ValueError when a required part is missing; other
    parts are allowed and count too."""
    missing = [name for name in REQUIRED_PARTS if name not in parts]
    if missing:
        raise ValueError(f"missing parts: {missing}")
    return {name: hashlib.sha256(parts[name]).hexdigest() for name in sorted(parts)}


def bundle_digest(parts: Mapping[str, bytes]) -> str:
    """SHA-256 (hex) of the UTF-8 bytes of json.dumps(pairs), pairs being the list of [name, digest] in sorted order of
    name. The order of the mapping does not matter."""
    pairs = [[name, digest] for name, digest in part_digests(parts).items()]
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


class Registry:
    """Immutable versions, and aliases that point to them. In memory; a real one keeps the same rules in a database."""

    def __init__(self) -> None:
        self._versions: dict[str, ModelVersion] = {}
        self._history: dict[str, list[str]] = {}  # alias -> every digest it has pointed to, oldest first
        self._withdrawn: set[str] = set()

    def register(self, parts: Mapping[str, bytes], lineage: Mapping[str, str]) -> str:
        """Store a version and return its digest. The same parts again return the same digest and change nothing, the
        lineage first given included."""
        digest = bundle_digest(parts)
        if digest not in self._versions:
            self._versions[digest] = ModelVersion(digest, part_digests(parts), lineage)
        return digest

    def version(self, digest: str) -> ModelVersion:
        """KeyError when unknown."""
        return self._versions[digest]

    def resolve(self, alias: str) -> str:
        """The digest an alias points to. KeyError for an alias never set."""
        return self._history[alias][-1]

    def history(self, alias: str) -> tuple[str, ...]:
        """Every digest the alias has pointed to, oldest first; () for an alias never set."""
        return tuple(self._history.get(alias, ()))

    def move(self, alias: str, digest: str, expected: str | None) -> None:
        """Point alias to digest if it still points to expected (None: if it was never set); otherwise ConflictError.
        KeyError for an unknown digest, ValueError for a withdrawn one; both are checked before the conflict. Moving to
        the digest it already has adds nothing to the history. Nothing changes when an error is raised."""
        if digest not in self._versions:
            raise KeyError(digest)
        if digest in self._withdrawn:
            raise ValueError("this version was withdrawn")
        self._check_expected(alias, expected)
        history = self._history.setdefault(alias, [])
        if not history or history[-1] != digest:
            history.append(digest)

    def rollback(self, alias: str, expected: str) -> str:
        """Withdraw expected, which alias must point to (otherwise ConflictError), and point alias to the last digest in
        its history that is not withdrawn. Returns that digest. A second rollback therefore goes further back and never
        returns to the bad version. Other aliases that point to expected stay where they are. LookupError, with nothing
        changed, when no such digest is left."""
        self._check_expected(alias, expected)
        bad = self._withdrawn | {expected}
        earlier = [digest for digest in self._history[alias] if digest not in bad]
        if not earlier:
            raise LookupError("no version to go back to")
        self._withdrawn.add(expected)
        self._history[alias].append(earlier[-1])
        return earlier[-1]

    def _check_expected(self, alias: str, expected: str | None) -> None:
        """Provided."""
        history = self.history(alias)
        current = history[-1] if history else None
        if current != expected:
            raise ConflictError(f"{alias} points to {current}, not to {expected}")


def stale_instances(target: str, loaded: Mapping[str, str | None]) -> tuple[str, ...]:
    """The instances, sorted, whose loaded digest is not target; None means that nothing is loaded. A release is done
    when this is empty, not when the alias has moved."""
    return tuple(sorted(name for name, digest in loaded.items() if digest != target))


# ---------------------------------------------------------------- traffic split
def bucket(user: str, salt: str) -> float:
    """A stable number in [0, 1): the first 8 bytes of SHA-256 of json.dumps([salt, user]) in UTF-8, read as a
    big-endian integer, shifted right by 11 bits and divided by 2**53. user is text everywhere: 42 and "42" would get
    different numbers."""
    raw = hashlib.sha256(json.dumps([salt, user]).encode()).digest()[:8]
    return (int.from_bytes(raw, "big") >> 11) / 2**53


def in_canary(user: str, salt: str, fraction: float) -> bool:
    """bucket(user, salt) < fraction, so a larger fraction keeps every user of a smaller one. ValueError unless
    0 <= fraction <= 1."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1]")
    return bucket(user, salt) < fraction


# ---------------------------------------------------------------- offline gate
def noninferiority_test(wins: int, losses: int, n: int, margin: float, alpha: float = 0.05) -> GateResult:
    """Is the new version worse by less than margin? Paired: both versions answered the same n questions, wins were
    right only with the new one, losses only with the old one. H0: accuracy(new) - accuracy(old) <= -margin.

    difference = (wins - losses) / n
    q = larger root of 2n q**2 - ((wins + losses)(1 - margin) - 2 margin (n - losses)) q - wins margin (1 - margin) = 0
    z = (wins - losses + n margin) / sqrt(n (2q + margin - margin**2))
    p_value = 1 - Phi(z), and passed when p_value <= alpha.

    q is the most likely share of wins when the true difference is exactly -margin. ValueError unless wins, losses >= 0,
    wins + losses <= n, n >= 1, 0 < margin < 1 and 0 < alpha < 1."""
    if min(wins, losses) < 0 or wins + losses > n or n < 1 or not 0 < margin < 1 or not 0 < alpha < 1:
        raise ValueError("counts, margin or alpha out of range")
    b = (wins + losses) * (1 - margin) - 2 * margin * (n - losses)
    q = (b + math.sqrt(b * b + 8 * n * wins * margin * (1 - margin))) / (4 * n)
    z = (wins - losses + n * margin) / math.sqrt(n * (2 * q + margin - margin**2))
    p_value = NormalDist().cdf(-z)
    return GateResult((wins - losses) / n, z, p_value, p_value <= alpha)


def slice_gate(
    counts: Mapping[str, tuple[int, int, int]], required: Sequence[str], margin: float, alpha: float = 0.05
) -> tuple[bool, dict[str, GateResult]]:
    """noninferiority_test on the (wins, losses, n) of every slice in counts, each at level alpha. The release passes
    only when all of them pass. ValueError when required is empty or one of its slices is missing from counts, since a
    slice nobody measured has not passed, or when a slice has n = 0 or other impossible counts."""
    missing = sorted(set(required) - set(counts))
    if not required or missing:
        raise ValueError(f"slices without a measurement: {missing}")
    results = {name: noninferiority_test(*count, margin, alpha) for name, count in counts.items()}
    return all(result.passed for result in results.values()), results


# ---------------------------------------------------------------- canary
@dataclass
class CanaryTest:
    """Sequential test on users that saw a failure. fraction of the users are in the canary. If a canary user is as
    likely to see a failure as any other, a user with a failure is a canary user with probability fraction; if ratio
    times as likely, with probability g = fraction * ratio / (fraction * ratio + 1 - fraction).

    fraction is the share in force while the failures happen: a new share needs a new test. Report only failures seen
    while every canary instance had the canary's digest loaded: otherwise the old version answers for the canary, and a
    bad one looks harmless. An instance that died is not such a gap: count deaths against an absolute limit that rolls
    back at once, or a canary that kills instances erases its own evidence.

    ValueError unless 0 < fraction < 1, 1 < ratio < infinity, 0 < alpha < 1 and 0 < beta < 1."""

    fraction: float
    ratio: float  # the smallest rise that must be caught, in the share of users with a failure, not of requests
    alpha: float = 0.05  # bound on the probability of rolling back a canary that is not worse
    beta: float = 0.05  # bound on the probability of promoting one that fails ratio times as often
    log_evidence: float = 0.0
    decision: Decision = "continue"
    seen: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        """Provided."""
        if not (0 < self.fraction < 1 and 1 < self.ratio < math.inf and 0 < self.alpha < 1 and 0 < self.beta < 1):
            raise ValueError("fraction, ratio, alpha or beta out of range")

    def observe(self, user: str, is_canary: bool) -> Decision:
        """Report one failed request, in order of time, and get the decision so far. Only the first failure of a user
        counts. It adds log(g / fraction) to log_evidence for a canary user, log((1 - g) / (1 - fraction)) otherwise.
        Then "rollback" when log_evidence >= log(1 / alpha), "promote" when log_evidence <= log(beta). A decision is
        final: afterwards nothing changes any more."""
        if self.decision != "continue" or user in self.seen:
            return self.decision
        self.seen.add(user)
        f = self.fraction
        g = f * self.ratio / (f * self.ratio + 1 - f)
        self.log_evidence += math.log(g / f) if is_canary else math.log((1 - g) / (1 - f))
        if self.log_evidence >= math.log(1 / self.alpha):
            self.decision = "rollback"
        elif self.log_evidence <= math.log(self.beta):
            self.decision = "promote"
        return self.decision


# ---------------------------------------------------------------- drift
def psi(reference: NDArray[np.int64], current: NDArray[np.int64]) -> NDArray[np.float64]:
    """Population stability index between histograms on the last axis. With 0.5 added to every count, p and q are the
    shares of each bin, and PSI = sum (p - q) log(p / q). Leading axes broadcast."""
    p = np.asarray(reference, dtype=np.float64) + 0.5
    q = np.asarray(current, dtype=np.float64) + 0.5
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    return np.asarray(((p - q) * np.log(p / q)).sum(axis=-1))


def drift_test(
    reference: NDArray[np.int64],
    current: NDArray[np.int64],
    min_psi: float,
    alpha: float,
    draws: int,
    rng: np.random.Generator,
) -> DriftResult:
    """Alarm when PSI is both large enough to matter (psi >= min_psi) and larger than sampling noise (p_value <= alpha).

    p_value: pool the two histograms into shares s = (reference + current) / total. Draw `draws` histograms of
    reference.sum() items from s, then `draws` of current.sum() items, with rng.multinomial in this order. p_value =
    (1 + number of simulated PSI >= the observed one) / (1 + draws).

    ValueError unless both are 1-D with the same number of bins, at least 2, no negative count and no empty histogram,
    draws >= 1, 0 < alpha < 1 and 0 <= min_psi < infinity."""
    reference, current = np.asarray(reference), np.asarray(current)
    if reference.ndim != 1 or reference.shape != current.shape or reference.size < 2:
        raise ValueError("need two histograms with the same two or more bins")
    if draws < 1 or not 0 < alpha < 1 or not 0 <= min_psi < math.inf:
        raise ValueError("draws, alpha or min_psi out of range")
    if min(reference.min(), current.min()) < 0 or 0 in (reference.sum(), current.sum()):
        raise ValueError("counts must not be negative and no histogram may be empty")
    observed = float(psi(reference, current))
    pooled = reference + current
    shares = pooled / pooled.sum()
    null = psi(rng.multinomial(reference.sum(), shares, draws), rng.multinomial(current.sum(), shares, draws))
    p_value = (1 + int((null >= observed).sum())) / (1 + draws)
    return DriftResult(observed, p_value, observed >= min_psi and p_value <= alpha)


def main() -> None:
    """One release that stops at the canary: the gate passes, the canary doubles the failure rate, its alias goes back,
    production never moves, and one instance lags."""
    registry = Registry()
    parts = {name: name.encode() for name in REQUIRED_PARTS}
    old = registry.register(parts, {"run": "r1"})
    new = registry.register({**parts, "weights": b"int8 weights"}, {"run": "r2", "parent": old})
    for alias in ("production", "canary"):
        registry.move(alias, old, expected=None)
    gate = noninferiority_test(wins=30, losses=34, n=1000, margin=0.02)
    print("gate:", gate)
    if not gate.passed:
        return
    registry.move("canary", new, expected=old)
    print("canary instances still to load:", stale_instances(new, {"gpu-0": new, "gpu-1": new}))  # () starts the count

    rng = np.random.default_rng(0)
    test = CanaryTest(fraction=0.1, ratio=2.0)
    users = 0
    while test.decision == "continue":
        user, users = f"u{users}", users + 1
        canary = in_canary(user, "release-2", test.fraction)
        if rng.random() < (0.02 if canary else 0.01):
            test.observe(user, canary)
    print(f"canary: {test.decision} after {users} users, {len(test.seen)} of them with a failure")
    if test.decision == "rollback":
        registry.rollback("canary", expected=new)
    else:
        registry.move("production", new, expected=old)
    print("production is the old version:", registry.resolve("production") == old)
    print("still to reload:", stale_instances(registry.resolve("canary"), {"gpu-0": old, "gpu-1": new}))


if __name__ == "__main__":
    main()
