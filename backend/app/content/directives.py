"""Block directives embedded in theory.md (`:::question`, `:::exercise`, `:::widget`, callouts).

The frontend renders them; the backend only needs to find references so `verify_content` can check them.
"""

from __future__ import annotations

import json
import re
from typing import Any, Final, Literal, NamedTuple, cast

DirectiveKind = Literal["question", "exercise", "widget"]

_DIRECTIVE: Final = re.compile(r"^:::(question|exercise|widget)[ \t]+(\S+)(?:[ \t]+(.*?))?[ \t]*$", re.MULTILINE)
_FENCE: Final = re.compile(r"^(```|~~~).*?^\1[ \t]*$", re.MULTILINE | re.DOTALL)
_CALLOUT_OPEN: Final = re.compile(r"^:::(note|warning|tip)[ \t]*$")
_CALLOUT_CLOSE: Final = re.compile(r"^:::[ \t]*$")


class Directive(NamedTuple):
    kind: DirectiveKind
    target: str
    props: dict[str, Any]
    line: int
    error: str | None = None


def find_directives(markdown: str) -> tuple[Directive, ...]:
    """Reference directives outside fenced code blocks, in document order."""
    searchable = _FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), markdown)
    in_callout = _callout_lines(searchable)
    found = (_parse(match, searchable) for match in _DIRECTIVE.finditer(searchable))
    return tuple(
        d._replace(error=f":::{d.kind} {d.target} is inside a callout, where it is not rendered")
        if d.line in in_callout and d.error is None
        else d
        for d in found
    )


def _callout_lines(text: str) -> set[int]:
    """1-based numbers of the lines inside `:::note|warning|tip` blocks; the page renders those as plain text."""
    inside: set[int] = set()
    open_ = False
    for number, line in enumerate(text.split("\n"), start=1):
        if open_:
            if _CALLOUT_CLOSE.match(line):
                open_ = False
            else:
                inside.add(number)
        elif _CALLOUT_OPEN.match(line):
            open_ = True
    return inside


def _parse(match: re.Match[str], text: str) -> Directive:
    kind = cast(DirectiveKind, match[1])  # the regex only matches the three kinds
    line = text.count("\n", 0, match.start()) + 1
    raw_props = match[3]
    if kind != "widget" or not raw_props:
        error = f"unexpected text after :::{kind} {match[2]}" if raw_props else None
        return Directive(kind, match[2], {}, line, error)
    try:
        props = json.loads(raw_props)
    except json.JSONDecodeError as exc:
        return Directive(kind, match[2], {}, line, f"widget props are not valid JSON: {exc.msg}")
    if not isinstance(props, dict):
        return Directive(kind, match[2], {}, line, "widget props must be a JSON object")
    return Directive(kind, match[2], props, line)
