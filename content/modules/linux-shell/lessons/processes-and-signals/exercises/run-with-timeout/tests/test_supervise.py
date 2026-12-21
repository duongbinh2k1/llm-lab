import ast
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import supervise
from supervise import Result, run_with_timeout


def is_alive(pid: int) -> bool:
    """True if pid runs; a zombie (dead, not yet reaped by its new parent) counts as dead."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], check=False, capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def wait_dead(pid: int, within_s: float = 2.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if not is_alive(pid):
            return True
        time.sleep(0.02)
    return not is_alive(pid)


def grandchild_pid(stdout: str) -> int:
    for line in stdout.splitlines():
        if line.startswith("grandchild "):
            return int(line.split()[1])
    raise AssertionError(f"the command did not report its grandchild; stdout was {stdout!r}")


def test_returns_output_and_exit_code():
    result = run_with_timeout([sys.executable, "-c", "print('hello'); raise SystemExit(3)"], timeout_s=10)
    assert result == Result(returncode=3, stdout="hello\n", timed_out=False)


def test_finishes_without_waiting_for_the_timeout():
    start = time.monotonic()
    result = run_with_timeout(["echo", "fast"], timeout_s=20)
    assert time.monotonic() - start < 5
    assert result.stdout == "fast\n" and result.returncode == 0 and not result.timed_out


def test_reports_death_by_signal_as_negative_code():
    result = run_with_timeout([sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"], 10)
    assert result.returncode == -15 and not result.timed_out


def test_timeout_kills_the_grandchild_too():
    script = "sleep 30 & echo grandchild $!; wait"
    start = time.monotonic()
    result = run_with_timeout(["bash", "-c", script], timeout_s=0.5, grace_s=1.0)
    elapsed = time.monotonic() - start
    assert result.timed_out
    assert result.returncode in (-15, -9)
    assert elapsed < 5, f"took {elapsed:.1f}s: the grandchild kept the call waiting"
    assert wait_dead(grandchild_pid(result.stdout)), "the grandchild `sleep` survived: signal the whole group"


def test_sigterm_lets_the_command_clean_up(tmp_path):
    marker = tmp_path / "cleaned"
    program = (
        "import signal, sys, time\n"
        f"def stop(*_):\n    open({str(marker)!r}, 'w').write('ok')\n    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('ready', flush=True)\n"
        "time.sleep(30)\n"
    )
    start = time.monotonic()
    result = run_with_timeout([sys.executable, "-c", program], timeout_s=1.0, grace_s=3.0)
    elapsed = time.monotonic() - start
    assert result.timed_out
    assert marker.read_text() == "ok", "the command never got SIGTERM: send SIGTERM before SIGKILL"
    assert elapsed < 3.0, f"took {elapsed:.1f}s: return as soon as the group exits, do not sleep the whole grace period"
    assert result.returncode == 0
    assert result.stdout == "ready\n"


def test_sigterm_reaches_the_grandchild(tmp_path):
    marker = tmp_path / "grandchild-cleaned"
    program = (
        "import signal, sys, time\n"
        f"def stop(*_):\n    open({str(marker)!r}, 'w').write('ok')\n    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "time.sleep(30)\n"
    )
    script = f'{sys.executable} -c "$PROGRAM" & echo grandchild $!; wait'
    result = run_with_timeout(["env", f"PROGRAM={program}", "bash", "-c", script], timeout_s=2.0, grace_s=3.0)
    assert result.timed_out
    assert wait_dead(grandchild_pid(result.stdout))
    assert marker.exists(), "the grandchild never got SIGTERM: send SIGTERM to the whole group, not just the child"


def test_sigkill_after_grace_when_sigterm_is_ignored():
    script = "trap '' TERM; sleep 30 & echo grandchild $!; wait; wait"
    start = time.monotonic()
    result = run_with_timeout(["bash", "-c", script], timeout_s=0.5, grace_s=0.5)
    elapsed = time.monotonic() - start
    assert result.timed_out and result.returncode == -9
    assert elapsed < 5
    assert wait_dead(grandchild_pid(result.stdout))


def test_leftover_grandchild_is_killed_even_when_the_child_exits_in_time():
    # The child exits at once; the grandchild closed stdout, so nothing keeps the call waiting.
    script = "sleep 30 >/dev/null 2>&1 & echo grandchild $!; exit 0"
    result = run_with_timeout(["bash", "-c", script], timeout_s=10)
    assert result.returncode == 0 and not result.timed_out
    assert wait_dead(grandchild_pid(result.stdout)), "a grandchild was left running after the call returned"


def test_partial_output_is_kept_on_timeout():
    program = "import time\nfor i in range(3):\n    print(i, flush=True)\ntime.sleep(30)\n"
    result = run_with_timeout([sys.executable, "-c", program], timeout_s=1.0, grace_s=0.5)
    assert result.timed_out and result.stdout == "0\n1\n2\n"


def test_no_shell_and_no_preexec_fn():
    tree = ast.parse(inspect.getsource(supervise))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in {"shell", "preexec_fn"}:
            pytest.fail(f"do not pass {node.arg}=")
