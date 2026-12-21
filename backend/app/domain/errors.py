"""Domain errors. Services raise these; `app.main` maps them to HTTP in exactly one place."""

from __future__ import annotations


class LabError(Exception):
    """A business rule was violated (HTTP 400)."""


class NotFound(LabError):
    """A module, lesson, question, exercise, hint or solution does not exist (HTTP 404)."""


class InvalidInput(LabError):
    """Malformed id, forbidden file, illegal path or unsupported type (HTTP 422)."""


class ContentError(LabError):
    """A content file is broken. This is an authoring bug, reported by `verify_content`."""


class Unavailable(LabError):
    """A capacity limit is reached, such as the number of open terminals; retry later (WebSocket close 1013)."""
