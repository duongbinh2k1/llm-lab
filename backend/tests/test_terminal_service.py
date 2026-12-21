"""TerminalService with fakes: the pump and the limit, without a real shell or socket."""

from __future__ import annotations

import asyncio

import pytest

from app.domain.errors import LabError, Unavailable
from app.domain.terminal import TerminalSize
from app.services.terminal import INPUT_DROPPED, TerminalService

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"  # the terminal is built on asyncio's event loop (add_reader)


class FakeSession:
    def __init__(self, accept_input: bool = True) -> None:
        self.output: asyncio.Queue[bytes] = asyncio.Queue()
        self.written: list[bytes] = []
        self.sizes: list[TerminalSize] = []
        self.accept_input = accept_input
        self.closed = False

    async def read(self) -> bytes:
        return await self.output.get()

    def write(self, data: bytes) -> bool:
        if self.accept_input:
            self.written.append(data)
        return self.accept_input

    def resize(self, size: TerminalSize) -> None:
        self.sizes.append(size)

    async def close(self) -> None:
        self.closed = True


class FakeConnection:
    def __init__(self, messages: list[str | None]) -> None:
        self.incoming: asyncio.Queue[str | None] = asyncio.Queue()
        for message in messages:
            self.incoming.put_nowait(message)
        self.sent: list[bytes] = []

    async def receive(self) -> str | None:
        return await self.incoming.get()

    async def send(self, data: bytes) -> None:
        self.sent.append(data)


def service(session: FakeSession, max_open: int = 1) -> TerminalService:
    return TerminalService(lambda _: session, max_open)


async def test_routes_typing_and_resizes_then_closes_when_the_client_leaves() -> None:
    session = FakeSession()
    connection = FakeConnection(["ls\r", '{"resize": [100, 30]}', '{"resize": [0, 0]}', None])
    await service(session).serve(connection)
    assert session.written == [b"ls\r"]
    assert session.sizes == [TerminalSize(cols=100, rows=30)]
    assert session.closed


async def test_forwards_output_until_the_shell_ends() -> None:
    session = FakeSession()
    for chunk in (b"hello", b" world", b""):
        session.output.put_nowait(chunk)
    connection = FakeConnection([])  # the client never speaks or leaves
    await asyncio.wait_for(service(session).serve(connection), timeout=2)
    assert connection.sent == [b"hello", b" world"]


async def test_notices_a_departed_client_while_the_shell_is_silent_and_not_reading() -> None:
    session = FakeSession(accept_input=False)
    connection = FakeConnection(["x" * 10, None])
    await asyncio.wait_for(service(session).serve(connection), timeout=2)
    assert connection.sent == [INPUT_DROPPED]
    assert session.closed


async def test_refuses_past_the_limit_and_frees_the_slot_after_an_error() -> None:
    terminals = service(FakeSession())
    async with terminals.open(TerminalSize(80, 24)):
        with pytest.raises(Unavailable):
            async with terminals.open(TerminalSize(80, 24)):
                pass
    with pytest.raises(RuntimeError):
        async with terminals.open(TerminalSize(80, 24)):
            raise RuntimeError("boom")
    async with terminals.open(TerminalSize(80, 24)) as session:
        assert session is not None


async def test_spawn_failure_is_a_lab_error_and_frees_the_slot() -> None:
    def broken(_: TerminalSize) -> FakeSession:
        raise FileNotFoundError("workspace is gone")

    terminals = TerminalService(broken, 1)
    for _ in range(2):
        with pytest.raises(LabError, match="cannot start a shell"):
            async with terminals.open(TerminalSize(80, 24)):
                pass
