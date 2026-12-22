"""Running one child process under hard limits.

These limits only keep the lab from hanging. The security boundary is the rootless container
(docs/05-execution-security.md); memory and process count are capped there, because
`setrlimit` on memory is unreliable with PyTorch/CUDA. The GPU is shared whole: nothing caps VRAM or load.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

from app.domain.execution import ProcessResult

OUTPUT_LIMIT_CHARS: Final = 60_000
TRUNCATION_NOTICE: Final = "\n[output truncated]"
FILE_SIZE_LIMIT_BYTES: Final = 200 * 1024 * 1024
_MAX_BYTES_PER_CHAR: Final = 4  # UTF-8
_EXIT_NOT_FOUND: Final = 127
_RLIMIT_SHIM: Final = f"""
import os, resource, sys
cpu, fsize = int(sys.argv[1]), int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
try:
    os.execvp(sys.argv[3], sys.argv[3:])
except OSError as exc:
    print(exc, file=sys.stderr)
    os._exit({_EXIT_NOT_FOUND})
"""


@dataclass(frozen=True)
class ProcessLimits:
    timeout_s: float

    @property
    def cpu_s(self) -> int:
        return int(self.timeout_s * 4 + 10)


def run_process(
    command: Sequence[str],
    cwd: Path,
    limits: ProcessLimits,
    env: Mapping[str, str] | None = None,
) -> ProcessResult:
    """Run `command` in `cwd`; on timeout, SIGKILL its whole process group."""
    # Output goes to files rather than pipes: RLIMIT_FSIZE caps it, and a chatty program cannot fill our memory.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                _limited(command, limits),
                cwd=cwd,
                env=dict(env) if env is not None else None,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,  # own process group, so the whole tree can be killed
            )
        except OSError as exc:
            return ProcessResult(returncode=_EXIT_NOT_FOUND, stdout="", stderr=str(exc), duration_ms=0, timed_out=False)
        timed_out = _wait(proc, limits.timeout_s)
        duration_ms = int((time.monotonic() - started) * 1000)
        return ProcessResult(
            returncode=proc.returncode,
            stdout=_read_capped(out),
            stderr=_read_capped(err),
            duration_ms=duration_ms,
            timed_out=timed_out,
        )


def _wait(proc: subprocess.Popen[bytes], timeout_s: float) -> bool:
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_group(proc.pid)
        proc.wait()
        return True
    # The leader may exit while children it spawned keep running; never leave them behind.
    _kill_group(proc.pid)
    return False


def _kill_group(pgid: int) -> None:
    # ESRCH: the group is already empty. EPERM: only processes we do not own remain; none of ours is left.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)


def _limited(command: Sequence[str], limits: ProcessLimits) -> list[str]:
    """Prefix `command` with a tiny shim that sets rlimits on itself, then execs the real program.

    `preexec_fn` would be simpler but is unsafe in a threaded server (the forked child can deadlock on a
    lock another thread held), and the server runs handlers in a thread pool.
    """
    return [
        sys.executable, "-I", "-S", "-c", _RLIMIT_SHIM,
        str(limits.cpu_s), str(FILE_SIZE_LIMIT_BYTES), *command,
    ]  # fmt: skip


def _read_capped(stream: IO[bytes]) -> str:
    stream.seek(0)
    head = stream.read(OUTPUT_LIMIT_CHARS * _MAX_BYTES_PER_CHAR + 1)
    text = head.decode("utf-8", errors="replace")
    overflow = stream.read(1) != b""
    if len(text) > OUTPUT_LIMIT_CHARS or overflow:
        return text[:OUTPUT_LIMIT_CHARS] + TRUNCATION_NOTICE
    return text
