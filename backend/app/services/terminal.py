"""Lab terminals: opening shells (at most a fixed number at once) and pumping a client to and from one."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Final

from app.domain.errors import LabError, Unavailable
from app.domain.terminal import (
    DEFAULT_SIZE,
    Ignored,
    Keystrokes,
    Resize,
    TerminalConnection,
    TerminalSession,
    TerminalSize,
    parse_client_message,
)

SpawnTerminal = Callable[[TerminalSize], TerminalSession]

# Written into the terminal itself, where the learner is looking, when a paste cannot be accepted.
INPUT_DROPPED: Final = b"\r\n[lab] input dropped: the running program is not reading it\r\n"


class TerminalService:
    """Each open terminal is a live shell with its own jobs; a pile of forgotten tabs must not add up.

    The count lives on the event loop that serves WebSockets, so it needs no lock.
    """

    def __init__(self, spawn: SpawnTerminal, max_open: int) -> None:
        self._spawn = spawn
        self._max_open = max_open
        self._open = 0

    async def serve(self, connection: TerminalConnection) -> None:
        """Run one shell for `connection` until the client leaves or the shell exits.

        Raises `Unavailable` when the limit is reached and `LabError` when no shell can be started.
        """
        async with self.open(DEFAULT_SIZE) as session:
            await _bridge(connection, session)

    @asynccontextmanager
    async def open(self, size: TerminalSize) -> AsyncIterator[TerminalSession]:
        """A new shell, closed (with everything left in its session) when the block exits."""
        if self._open >= self._max_open:
            raise Unavailable(f"too many open terminals (max {self._max_open}); close one and retry")
        self._open += 1
        try:
            try:
                session = self._spawn(size)
            except OSError as exc:  # missing workspace, no free pty, fd limit
                raise LabError(f"cannot start a shell: {exc}") from exc
            try:
                yield session
            finally:
                await session.close()
        finally:
            self._open -= 1


async def _bridge(connection: TerminalConnection, session: TerminalSession) -> None:
    """Both directions at once. Input never waits on the shell, so a departed client is always noticed."""
    tasks = [
        asyncio.create_task(_shell_to_client(connection, session)),
        asyncio.create_task(_client_to_shell(connection, session)),
    ]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()  # an unexpected error must surface, not vanish with the task
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _shell_to_client(connection: TerminalConnection, session: TerminalSession) -> None:
    while chunk := await session.read():
        await connection.send(chunk)


async def _client_to_shell(connection: TerminalConnection, session: TerminalSession) -> None:
    while (text := await connection.receive()) is not None:
        match parse_client_message(text):
            case Resize(size):
                session.resize(size)
            case Keystrokes(data):
                if not session.write(data):
                    await connection.send(INPUT_DROPPED)
            case Ignored():
                pass
