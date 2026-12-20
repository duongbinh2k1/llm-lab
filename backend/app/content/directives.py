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


class Directive(NamedTuple):
    kind: DirectiveKind
    target: str
    props: dict[str, Any]
    line: int
    error: str | None = None


def find_directives(markdown: str) -> tuple[Directive, ...]:
    """Reference directives outside fenced code blocks, in document order."""
    searchable = _FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), markdown)
    return tuple(_parse(match, searchable) for match in _DIRECTIVE.finditer(searchable))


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
