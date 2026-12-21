from __future__ import annotations

import os
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.container import build_container
from app.domain.errors import InvalidInput
from app.domain.terminal import Ignored, Keystrokes, Resize, TerminalSize, parse_client_message
from app.main import create_app
from app.settings import Settings
from tests.conftest import FakeClock

TERMINAL = "ws://localhost:8000/api/terminal"
MAX_CHUNKS = 5000


@pytest.fixture
def lab(settings: Settings, clock: FakeClock) -> Iterator[TestClient]:
    shell = replace(settings, shell="/bin/sh", max_terminals=1)  # noqa: S604 (a setting, not subprocess shell=True)
    with TestClient(create_app(build_container(shell, clock)), base_url="http://localhost:8000") as client:
        yield client


def read_until(ws: WebSocketTestSession, marker: str) -> str:
    """Output up to and including `marker`. Commands use $((...)) so their echo never contains it."""
    seen = ""
    for _ in range(MAX_CHUNKS):
        seen += ws.receive_bytes().decode("utf-8", errors="replace")
        if marker in seen:
            return seen
    raise AssertionError(f"{marker!r} never appeared in: {seen[-500:]!r}")


def drain(ws: WebSocketTestSession) -> None:
    for _ in range(MAX_CHUNKS):
        ws.receive_bytes()


def wait_gone(pid: int, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


class TestTerminalSize:
    def test_accepts_a_normal_size(self) -> None:
        assert TerminalSize(cols=120, rows=40).cols == 120

    @pytest.mark.parametrize(("cols", "rows"), [(0, 24), (80, 0), (1001, 24), (80, 501)])
    def test_rejects_out_of_range(self, cols: int, rows: int) -> None:
        with pytest.raises(InvalidInput):
            TerminalSize(cols=cols, rows=rows)


class TestClientMessages:
    def test_plain_text_is_typing(self) -> None:
        assert parse_client_message("ls -la\r") == Keystrokes(b"ls -la\r")

    def test_resize_is_a_control_message(self) -> None:
        assert parse_client_message('{ "resize": [120, 40] }') == Resize(TerminalSize(cols=120, rows=40))

    @pytest.mark.parametrize(
        "text",
        [
            '{"resize": [0, 10]}',
            '{"resize": [80]}',
            '{"resize": "big"}',
            '{"resize": [true, 2]}',
            '{"resize": [80, 24], "x": 1}',
        ],
    )
    def test_malformed_resize_is_never_typed(self, text: str) -> None:
        assert parse_client_message(text) == Ignored()

    @pytest.mark.parametrize("text", ["{", '{"other": 1}', "[1, 2]", '{"a": } resize'])
    def test_other_braces_are_typing(self, text: str) -> None:
        assert parse_client_message(text) == Keystrokes(text.encode())


class TestTerminalSocket:
    def test_runs_commands_in_the_workspace(self, lab: TestClient, settings: Settings) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("echo at-$((40+2)); pwd\n")
            output = read_until(ws, str(settings.workspace_dir.resolve()))
        assert "at-42" in output

    def test_resize_reaches_the_pty(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text('{"resize": [132, 43]}')
            ws.send_text("echo size-$((1+1)) $(stty size)\n")
            assert "size-2 43 132" in read_until(ws, "43 132")

    def test_bad_resize_never_reaches_the_shell(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text('{"resize": [0, 10]}')
            ws.send_text("echo alive-$((2+3))\n")
            output = read_until(ws, "alive-5")
        assert "resize" not in output  # the tty would have echoed it had it been typed

    def test_heavy_output_arrives_whole(self, lab: TestClient) -> None:
        """More output than the pending-chunk limit: reading pauses and resumes without losing anything."""
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("head -c 3000000 /dev/zero | tr '\\0' x; echo; echo done-$((2+2))\n")
            output = read_until(ws, "done-4")
        assert output.count("x") >= 3_000_000

    def test_exit_closes_the_socket(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("exit\n")
            with pytest.raises(WebSocketDisconnect) as closed:
                drain(ws)
        assert closed.value.code == 1000

    def test_disconnect_kills_the_shell(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("echo pid=$$ end-$((3*3))\n")
            output = read_until(ws, "end-9")
        pid = int(output.split("pid=")[-1].split()[0])
        assert wait_gone(pid)

    def test_refuses_more_than_the_limit(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as first:
            first.send_text("echo one-$((0+1))\n")
            read_until(first, "one-1")
            with lab.websocket_connect(TERMINAL) as second, pytest.raises(WebSocketDisconnect) as refused:
                second.receive_bytes()
        assert refused.value.code == 1013
        with lab.websocket_connect(TERMINAL) as again:  # the slot is free once the first one closed
            again.send_text("echo two-$((1+1))\n")
            read_until(again, "two-2")

    def test_foreign_origin_is_refused(self, lab: TestClient) -> None:
        with (
            pytest.raises(WebSocketDisconnect) as refused,
            lab.websocket_connect(TERMINAL, headers={"origin": "https://evil.example"}),
        ):
            pass
        assert refused.value.code == 1008

    def test_missing_shell_reports_and_closes(self, settings: Settings, clock: FakeClock, tmp_path: Path) -> None:
        broken = replace(settings, shell=str(tmp_path / "no-such-shell"))
        with (
            TestClient(create_app(build_container(broken, clock)), base_url="http://localhost:8000") as client,
            client.websocket_connect(TERMINAL) as ws,
        ):
            assert "cannot start" in read_until(ws, "cannot start")


class TestCleanup:
    def test_shell_ignoring_hangup_is_killed(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("trap '' HUP; echo pid=$$ end-$((4*4))\n")
            output = read_until(ws, "end-16")
        assert wait_gone(int(output.split("pid=")[-1].split()[0]))

    @pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="session cleanup reads /proc (Linux)")
    def test_background_job_ignoring_hangup_is_killed(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("(trap '' HUP; exec sleep 300) & echo job=$! end-$((5*5))\n")
            output = read_until(ws, "end-25")
        assert wait_gone(int(output.split("job=")[-1].split()[0]))

    def test_shell_exit_ends_the_session_while_a_job_holds_the_pty(self, lab: TestClient) -> None:
        with lab.websocket_connect(TERMINAL) as ws:
            ws.send_text("sleep 300 & exit\n")
            with pytest.raises(WebSocketDisconnect) as closed:
                drain(ws)
        assert closed.value.code == 1000

    def test_missing_workspace_closes_with_a_reason(self, settings: Settings, clock: FakeClock, tmp_path: Path) -> None:
        lab = build_container(replace(settings, shell="/bin/sh"), clock)  # noqa: S604 (a setting)
        with TestClient(create_app(lab), base_url="http://localhost:8000") as client:
            settings.workspace_dir.rmdir()
            with pytest.raises(WebSocketDisconnect) as closed, client.websocket_connect(TERMINAL) as ws:
                ws.receive_bytes()
        assert closed.value.code == 1011
        assert "cannot start a shell" in closed.value.reason
