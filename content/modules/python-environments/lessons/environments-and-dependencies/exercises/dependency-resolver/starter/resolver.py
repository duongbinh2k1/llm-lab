"""A miniature dependency resolver: PEP 440 release versions, specifiers and backtracking search."""

from __future__ import annotations

from collections.abc import Mapping

Version = tuple[int, ...]
Index = Mapping[str, Mapping[str, Mapping[str, str]]]


class ResolutionError(Exception):
    """No combination of versions satisfies every requirement."""


def parse_version(text: str) -> Version:
    """'1.10.0' -> (1, 10): numeric segments with trailing zeros dropped, so 1.0 == 1.0.0.

    Raise ValueError for anything that is not dot-separated ASCII digits (no spaces, no letters).
    """
    raise NotImplementedError


def matches(version: str, specifier: str) -> bool:
    """Whether a release version satisfies every comma-separated clause; an empty specifier matches all.

    Clauses: ==, !=, <, <=, >, >= followed by a version; ==X.* and !=X.* (prefix); ~=X.Y (needs two or
    more segments). Spaces around clauses and operators are allowed. Raise ValueError if any clause is
    malformed, even when an earlier clause already fails.
    """
    raise NotImplementedError


def resolve(requirements: Mapping[str, str], index: Index) -> dict[str, str]:
    """Pick one version per needed package so that every specifier holds, preferring newer versions.

    `requirements` maps a package to a specifier; `index` maps package -> version -> {dependency: specifier}.
    Return {package: version} for every package needed (directly or not) and nothing else.
    A package missing from the index has no versions: a version that depends on it cannot be picked, so the
    search backtracks. Raise ResolutionError when no combination works.
    """
    raise NotImplementedError
