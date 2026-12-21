"""A miniature dependency resolver: PEP 440 release versions, specifiers and backtracking search."""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Mapping

Version = tuple[int, ...]
Index = Mapping[str, Mapping[str, Mapping[str, str]]]

_VERSION = re.compile(r"[0-9]+(\.[0-9]+)*")
_CLAUSE = re.compile(r"(~=|==|!=|<=|>=|<|>)\s*([0-9]+(?:\.[0-9]+)*)(\.\*)?")
_COMPARE: dict[str, Callable[[Version, Version], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


class ResolutionError(Exception):
    """No combination of versions satisfies every requirement."""


def parse_version(text: str) -> Version:
    """'1.10.0' -> (1, 10): numeric segments with trailing zeros dropped, so 1.0 == 1.0.0."""
    if not _VERSION.fullmatch(text):
        raise ValueError(f"not a release version: {text!r}")
    parts = [int(part) for part in text.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _padded(version: Version, length: int) -> Version:
    return version + (0,) * (length - len(version))


def _prefix_match(version: Version, prefix: Version) -> bool:
    return _padded(version, len(prefix))[: len(prefix)] == prefix


def _clause_matches(version: Version, op: str, target_text: str, wildcard: bool) -> bool:
    raw = tuple(int(part) for part in target_text.split("."))
    if wildcard:
        if op not in ("==", "!="):
            raise ValueError(f"'.*' is only allowed with == and !=, not {op}")
        return _prefix_match(version, raw) == (op == "==")
    target = parse_version(target_text)
    if op == "~=":
        if len(raw) < 2:
            raise ValueError("~= needs at least two segments, e.g. ~=2.2")
        return version >= target and _prefix_match(version, raw[:-1])
    return _COMPARE[op](version, target)


def matches(version: str, specifier: str) -> bool:
    """Whether a release version satisfies every comma-separated clause; an empty specifier matches all."""
    parsed = parse_version(version)
    clauses = []
    for clause in (part.strip() for part in specifier.split(",")):
        found = _CLAUSE.fullmatch(clause) if clause else None
        if clause and not found:
            raise ValueError(f"bad specifier clause: {clause!r}")
        if found:
            clauses.append(found.groups())
    return all(_clause_matches(parsed, op, target, wildcard is not None) for op, target, wildcard in clauses)


def _allowed(version: str, specifiers: list[str]) -> bool:
    return all(matches(version, specifier) for specifier in specifiers)


def _search(
    index: Index, pinned: dict[str, str], constraints: dict[str, list[str]], order: list[str], missing: set[str]
) -> dict[str, str] | None:
    pending = next((name for name in order if name not in pinned), None)
    if pending is None:
        return pinned
    if pending not in index:
        missing.add(pending)  # no candidates: the choice that needed it fails, and the search backtracks
        return None
    candidates = sorted(index[pending], key=parse_version, reverse=True)
    for version in candidates:
        if not _allowed(version, constraints[pending]):
            continue
        dependencies = index[pending][version]
        if any(name in pinned and not matches(pinned[name], spec) for name, spec in dependencies.items()):
            continue
        next_constraints = {name: list(specs) for name, specs in constraints.items()}
        next_order = list(order)
        for name, spec in dependencies.items():
            next_constraints.setdefault(name, []).append(spec)
            if name not in next_order:
                next_order.append(name)
        result = _search(index, {**pinned, pending: version}, next_constraints, next_order, missing)
        if result is not None:
            return result
    return None


def resolve(requirements: Mapping[str, str], index: Index) -> dict[str, str]:
    """Pick one version per needed package so that every specifier holds, preferring newer versions.

    `requirements` maps a package to a specifier; `index` maps package -> version -> {dependency: specifier}.
    """
    for spec in requirements.values():
        matches("0", spec)  # reject a malformed requirement before searching
    constraints = {name: [spec] for name, spec in requirements.items()}
    missing: set[str] = set()
    result = _search(index, {}, constraints, list(requirements), missing)
    if result is None:
        unknown = f" (not in the index: {', '.join(sorted(missing))})" if missing else ""
        raise ResolutionError(f"no combination of versions satisfies the requirements{unknown}")
    return result
