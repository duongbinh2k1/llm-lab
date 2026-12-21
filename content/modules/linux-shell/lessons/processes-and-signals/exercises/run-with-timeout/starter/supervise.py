import os  # noqa: F401 (you will need os.killpg)
import signal  # noqa: F401 (and signal.SIGTERM / signal.SIGKILL)
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Result:
    returncode: int
    stdout: str
    timed_out: bool


def run_with_timeout(argv: list[str], timeout_s: float, grace_s: float = 1.0) -> Result:
    """Run argv; past timeout_s, SIGTERM its whole process group, then SIGKILL after grace_s. Leave nothing alive."""
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)  # TODO: its own process group
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()  # TODO: SIGTERM the whole group, wait grace_s, then SIGKILL the whole group
        raise NotImplementedError("stop the whole process group on timeout") from None
    return Result(proc.returncode, out, timed_out=False)  # TODO: nothing of the command may outlive this call


if __name__ == "__main__":
    print(run_with_timeout(["echo", "hello"], timeout_s=5))
    # A shell that starts a grandchild and waits for it: after the timeout, both must be gone.
    print(run_with_timeout(["bash", "-c", "sleep 30 & echo started; wait"], timeout_s=0.5))
