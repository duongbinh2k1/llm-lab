import os
import signal
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Result:
    returncode: int
    stdout: str
    timed_out: bool


def _signal_group(pgid: int, sig: signal.Signals) -> bool:
    """Send sig to the whole group; False if no process of the group is left."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        # macOS answers EPERM when the group holds only zombies waiting to be reaped: nothing left to stop.
        return False
    return True


def run_with_timeout(argv: list[str], timeout_s: float, grace_s: float = 1.0) -> Result:
    """Run argv; past timeout_s, SIGTERM its whole process group, then SIGKILL after grace_s. Leave nothing alive."""
    # A new session makes the command the leader of a new process group: its PGID is its PID.
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _signal_group(proc.pid, signal.SIGTERM)
        try:
            # Returns once the child has exited and every holder of the stdout pipe has closed it.
            out, _ = proc.communicate(timeout=grace_s)
        except subprocess.TimeoutExpired:
            _signal_group(proc.pid, signal.SIGKILL)
            # Unbounded on purpose: SIGKILL ends the whole group. Only a process that left the group with its own
            # setsid and kept stdout open could hold this; that needs a cgroup (a container), not killpg.
            out, _ = proc.communicate()
        timed_out = True
    else:
        timed_out = False
    # The child may have exited while a grandchild that closed its stdout is still running. The child is reaped
    # by now, so in theory its PGID could be reused; a live grandchild keeps the group (and its id) alive.
    _signal_group(proc.pid, signal.SIGKILL)
    return Result(proc.returncode, out, timed_out)


if __name__ == "__main__":
    print(run_with_timeout(["echo", "hello"], timeout_s=5))
    # A shell that starts a grandchild and waits for it: after the timeout, both must be gone.
    print(run_with_timeout(["bash", "-c", "sleep 30 & echo started; wait"], timeout_s=0.5))
