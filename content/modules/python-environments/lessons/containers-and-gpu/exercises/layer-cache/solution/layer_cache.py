"""A model of a container build cache: build context filtering and per-step cache keys."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence

CONFIG_INSTRUCTIONS = frozenset({"RUN", "ENV", "WORKDIR", "USER", "CMD", "ENTRYPOINT", "EXPOSE", "LABEL"})
_GLOB_CHARS = frozenset("*?")


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """'*' stays inside one path segment, '**' crosses any number of directories, '?' is one character."""
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def _clean(path: str) -> str:
    path = path.strip()
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _self_and_parents(path: str) -> list[str]:
    parts = path.split("/")
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def _matches(pattern: str, path: str) -> bool:
    """A pattern matches a path when it matches the path itself or one of its parent directories."""
    regex = _pattern_regex(pattern)
    return any(regex.fullmatch(candidate) for candidate in _self_and_parents(path))


def is_ignored(path: str, patterns: Sequence[str]) -> bool:
    """Whether .containerignore patterns exclude a context path; the last matching pattern decides."""
    ignored = False
    for raw in patterns:
        negated = raw.startswith("!")
        pattern = _clean(raw[1:] if negated else raw)
        if pattern and _matches(pattern, path):
            ignored = not negated
    return ignored


def parse_ignore(text: str) -> list[str]:
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def build_context(files: Mapping[str, bytes], ignore_text: str = "") -> dict[str, bytes]:
    """The files the builder receives: everything not excluded by the .containerignore text."""
    patterns = parse_ignore(ignore_text)
    return {path: content for path, content in files.items() if not is_ignored(path, patterns)}


def _keyword(step: str) -> str:
    return step.strip().split(maxsplit=1)[0].upper() if step.strip() else ""


def _copy_sources(arguments: list[str], context: Mapping[str, bytes]) -> list[str]:
    """Context paths a COPY brings in; a source that matches nothing is an error, as in a real build."""
    sources = arguments[:-1]
    if not sources:
        raise ValueError("COPY/ADD needs at least one source and a destination")
    selected: set[str] = set()
    for source in sources:
        cleaned = _clean(source)
        if cleaned in ("", "."):
            found = set(context)
        elif _GLOB_CHARS & set(cleaned):
            found = {path for path in context if _matches(cleaned, path)}
        else:
            found = {path for path in context if path == cleaned or path.startswith(cleaned + "/")}
        if not found:
            raise ValueError(f"source {source!r} matches nothing in the build context")
        selected |= found
    return sorted(selected)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _step_inputs(step: str, context: Mapping[str, bytes], build_args: Mapping[str, str]) -> list[str]:
    """What a step's key depends on besides the previous key and the instruction text."""
    keyword = _keyword(step)
    rest = step.strip()[len(keyword) :]
    if keyword in ("COPY", "ADD"):
        arguments = rest.split()
        if any(argument.startswith("--from=") for argument in arguments):
            return []  # copied from another stage or image, not from the context
        plain = [argument for argument in arguments if not argument.startswith("--")]
        return [f"{path}\0{hashlib.sha256(context[path]).hexdigest()}" for path in _copy_sources(plain, context)]
    if keyword == "ARG":
        name, _, default = rest.strip().partition("=")
        return [f"{name}={build_args.get(name, default)}"]
    if keyword in CONFIG_INSTRUCTIONS:
        return []
    raise ValueError(f"unsupported instruction: {step!r}")


def cache_keys(
    steps: Sequence[str], context: Mapping[str, bytes], build_args: Mapping[str, str] | None = None
) -> list[str]:
    """One cache key per step: hash of the previous key, the instruction text and the step's inputs."""
    if not steps or _keyword(steps[0]) != "FROM":
        raise ValueError("a Containerfile starts with FROM")
    args = build_args or {}
    keys = [_digest(steps[0].strip())]
    for step in steps[1:]:
        if _keyword(step) == "FROM":
            raise ValueError("only single-stage builds are modelled")
        keys.append(_digest(keys[-1], step.strip(), *_step_inputs(step, context, args)))
    return keys
