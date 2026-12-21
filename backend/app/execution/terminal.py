"""A real shell on a pseudo-terminal, driven from the event loop without blocking it.

There is no sandbox here on purpose: the shell has the learner's own rights, and the rootless container is
the boundary (docs/05-execution-security.md, "Terminal"; ADR-015). The rlimits of `process.py` do not apply
either, since a terminal may legitimately run a long training job.

Lifecycle: the shell leads its own session from the moment it is forked. Closing hangs it up (SIGHUP, as a
closed terminal window does), then after a grace period kills every process still in that session.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import logging
import os
import signal
import struct
import subprocess
import sys
import termios
from collections.abc import Callable
from pathlib import Path
from typing import Final

from app.domain.terminal import TerminalSize

READ_CHUNK_BYTES: Final = 64 * 1024
WRITE_CHUNK_BYTES: Final = 64 * 1024
# Output waiting for a slow client. Past this, the pty is no longer read, so the shell blocks on write
# (as on a real terminal) instead of the server buffering a runaway `yes` without bound.
MAX_PENDING_CHUNKS: Final = 64
# Input the shell has not read yet (a huge paste into `sleep`). Past this, input is refused, not buffered.
MAX_PENDING_INPUT_BYTES: Final = 1024 * 1024
HANGUP_GRACE_S: Final = 1.0
_EXIT_EXEC_FAILED: Final = 127
_PROC: Final = Path("/proc")
_STAT_SESSION: Final = 3  # index of the session id in /proc/<pid>/stat, counted after the command name
_log = logging.getLogger(__name__)
# Runs in the child, which `start_new_session` already made a session leader: take the pty as controlling
# terminal (so job control and Ctrl+C work), then become the shell. A shim instead of `preexec_fn`, which
# is unsafe in a threaded server (see process.py).
_SESSION_SHIM: Final = f"""
import fcntl, os, sys, termios
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.environ["TERM"] = "xterm-256color"
os.environ["COLORTERM"] = "truecolor"
try:
    os.execvp(sys.argv[1], sys.argv[1:])
except OSError as exc:
    print(f"cannot start {{sys.argv[1]}}: {{exc}}", file=sys.stderr)
    os._exit({_EXIT_EXEC_FAILED})
"""


class PtyTerminal:
    """Implements `app.domain.terminal.TerminalSession`. Create with `spawn` inside a running event loop."""

    def __init__(self, process: subprocess.Popen[bytes], master: int) -> None:
        self._process = process
        self._master = master
        self._loop = asyncio.get_running_loop()
        self._output: asyncio.Queue[bytes] = asyncio.Queue()
        self._input = bytearray()
        self._reading = False
        self._writing = False
        self._eof = False
        self._closed = False
        os.set_blocking(master, False)
        # The shell can exit while a background job still holds the pty open, so the pty never reports EOF;
        # watching the process itself ends the session either way.
        self._exited = self._loop.create_task(asyncio.to_thread(_wait_for_exit(process)))
        self._exited.add_done_callback(lambda _: self._finish())
        self._resume_reading()

    @classmethod
    def spawn(cls, shell: str, cwd: Path, size: TerminalSize) -> PtyTerminal:
        master, slave = os.openpty()
        try:
            _set_size(master, size)
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _SESSION_SHIM, shell],
                cwd=cwd,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,  # setsid in the child before exec: its group can be signalled at once
            )
        except BaseException:
            os.close(master)
            raise
        finally:
            os.close(slave)  # the child holds its own copy; ours would keep the pty open after the shell exits
        try:
            return cls(process, master)
        except BaseException:
            _signal_group(process.pid, signal.SIGKILL)
            process.wait()
            os.close(master)
            raise

    async def read(self) -> bytes:
        if self._eof and self._output.empty():
            return b""
        chunk = await self._output.get()
        if not self._eof and self._output.qsize() < MAX_PENDING_CHUNKS:
            self._resume_reading()
        return chunk

    def write(self, data: bytes) -> bool:
        if self._closed or self._eof:
            return True  # nobody is listening any more; the client learns that from `read`
        if len(self._input) + len(data) > MAX_PENDING_INPUT_BYTES:
            return False
        self._input += data
        if not self._writing:
            self._loop.add_writer(self._master, self._on_writable)
            self._writing = True
        return True

    def resize(self, size: TerminalSize) -> None:
        if self._closed or self._eof:
            return
        # The kernel sends SIGWINCH to the foreground job. A pty mid-teardown may refuse; nothing to resize then.
        with contextlib.suppress(OSError):
            _set_size(self._master, size)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pause_reading()
        self._pause_writing()
        self._finish()
        _signal_group(self._process.pid, signal.SIGHUP)  # bash forwards it to its jobs
        os.close(self._master)
        # Shielded: a cancelled handler (server shutdown) must still kill and reap what it started.
        await asyncio.shield(self._loop.create_task(self._reap()))

    async def _reap(self) -> None:
        try:
            await asyncio.wait_for(asyncio.shield(self._exited), HANGUP_GRACE_S)
        except TimeoutError:
            _signal_group(self._process.pid, signal.SIGKILL)
            await self._exited
        # The shell is a zombie until reaped below, so its pid (and session id) cannot be reused yet.
        _kill_session(self._process.pid)
        await asyncio.to_thread(self._process.wait)

    def _finish(self) -> None:
        """No more output: wake a pending `read` with the end-of-stream marker."""
        if self._eof:
            return
        self._eof = True
        self._pause_reading()
        self._output.put_nowait(b"")

    def _on_readable(self) -> None:
        try:
            chunk = os.read(self._master, READ_CHUNK_BYTES)
        except BlockingIOError:
            return
        except OSError as exc:
            # EIO: every writer of the pty is gone (Linux). Anything else would make the loop call us again
            # forever, so it ends the stream too, loudly.
            if exc.errno != errno.EIO:
                _log.warning("terminal read failed, closing it: %s", exc)
            chunk = b""
        if not chunk:
            self._finish()
            return
        self._output.put_nowait(chunk)
        if self._output.qsize() >= MAX_PENDING_CHUNKS:
            self._pause_reading()

    def _on_writable(self) -> None:
        try:
            written = os.write(self._master, self._input[:WRITE_CHUNK_BYTES])
        except BlockingIOError:
            return
        except OSError as exc:
            if exc.errno != errno.EIO:
                _log.warning("terminal write failed, dropping pending input: %s", exc)
            written = len(self._input)  # the shell is gone; `read` reports that
        del self._input[:written]
        if not self._input:
            self._pause_writing()

    def _resume_reading(self) -> None:
        if not self._reading and not self._closed and not self._eof:
            self._loop.add_reader(self._master, self._on_readable)
            self._reading = True

    def _pause_reading(self) -> None:
        if self._reading:
            self._loop.remove_reader(self._master)
            self._reading = False

    def _pause_writing(self) -> None:
        if self._writing:
            self._loop.remove_writer(self._master)
            self._writing = False


def _wait_for_exit(process: subprocess.Popen[bytes]) -> Callable[[], object]:
    """A blocking wait for the shell to exit that leaves it a zombie where the platform allows (Linux).

    Not reaping keeps its pid, and so its session id, reserved until `_kill_session` has run.
    """
    waitid = getattr(os, "waitid", None)
    if waitid is None:  # macOS: no waitid, and no /proc for `_kill_session` either
        return process.wait
    return lambda: waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)


def _set_size(fd: int, size: TerminalSize) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", size.rows, size.cols, 0, 0))


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    # The shell leads its own session, so its group id is its pid. ESRCH/EPERM: nothing of ours is left.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _kill_session(sid: int) -> None:
    """SIGKILL every process left in the shell's session: jobs run in their own groups and may ignore SIGHUP.

    Only `setsid` (or a tool built on it, like tmux) takes a process out of the session, which is the
    documented way to keep a job running after the tab closes. Without /proc (macOS) this is skipped.
    """
    for pid in _session_members(sid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)


def _session_members(sid: int) -> list[int]:
    members: list[int] = []
    with contextlib.suppress(OSError):
        for entry in _PROC.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
            except OSError:
                continue  # exited meanwhile
            # Fields after the command name, which may itself contain spaces or ')': state ppid pgrp session ...
            fields = stat.rpartition(")")[2].split()
            if len(fields) > _STAT_SESSION and int(fields[_STAT_SESSION]) == sid and int(entry.name) != sid:
                members.append(int(entry.name))
    return members
