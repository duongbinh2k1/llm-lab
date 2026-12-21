"""The interactive terminal, as the service and API layers see it (docs/04 "WebSocket /terminal")."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final, Protocol

from app.domain.errors import InvalidInput

MIN_SIZE: Final = 1
MAX_COLS: Final = 1000
MAX_ROWS: Final = 500


@dataclass(frozen=True)
class TerminalSize:
    cols: int
    rows: int

    def __post_init__(self) -> None:
        if not (MIN_SIZE <= self.cols <= MAX_COLS and MIN_SIZE <= self.rows <= MAX_ROWS):
            raise InvalidInput(f"terminal size out of range: {self.cols}x{self.rows}")


DEFAULT_SIZE: Final = TerminalSize(cols=80, rows=24)


class TerminalSession(Protocol):
    """One shell on its own pseudo-terminal.

    `close` hangs the shell up, then kills whatever is left in its session; only a process that left the
    session on purpose (`setsid`, tmux) outlives it (docs/05, "Terminal").
    """

    async def read(self) -> bytes:
        """The next chunk of output; `b""` once the shell has exited."""
        ...

    def write(self, data: bytes) -> bool:
        """Queue input for the shell; False if too much is already waiting (the input is then dropped)."""
        ...

    def resize(self, size: TerminalSize) -> None: ...

    async def close(self) -> None: ...


@dataclass(frozen=True)
class Resize:
    size: TerminalSize


@dataclass(frozen=True)
class Keystrokes:
    data: bytes


@dataclass(frozen=True)
class Ignored:
    """A control message the server does not understand or cannot apply; never typed into the shell."""


ClientMessage = Resize | Keystrokes | Ignored


def parse_client_message(text: str) -> ClientMessage:
    """Text from the client: a JSON object with a `resize` key is a control message, anything else is typing.

    A malformed control message is dropped rather than typed, so it can never run as a shell command.
    (A learner pasting such a JSON object as text gets it treated the same way; docs/04.)
    """
    if not text.lstrip().startswith("{"):
        return Keystrokes(text.encode("utf-8"))
    try:
        message = json.loads(text)
    except ValueError:
        return Keystrokes(text.encode("utf-8"))
    if not isinstance(message, dict) or "resize" not in message:
        return Keystrokes(text.encode("utf-8"))
    return _resize(message)


def _resize(message: dict[str, object]) -> ClientMessage:
    value = message["resize"]
    if len(message) != 1 or not isinstance(value, list) or len(value) != 2:  # noqa: PLR2004 (cols, rows)
        return Ignored()
    cols, rows = value
    if type(cols) is not int or type(rows) is not int:  # bool is an int subclass; refuse it too
        return Ignored()
    try:
        return Resize(TerminalSize(cols=cols, rows=rows))
    except InvalidInput:
        return Ignored()


class TerminalConnection(Protocol):
    """The client side of a terminal, as the transport (a WebSocket) presents it."""

    async def receive(self) -> str | None:
        """The next text message; None once the client has gone. Binary frames are not part of the protocol."""
        ...

    async def send(self, data: bytes) -> None: ...
