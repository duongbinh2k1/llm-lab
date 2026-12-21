import queue
import subprocess
import sys
import threading
from pathlib import Path

SCRIPT = str(Path(__file__).resolve().parent.parent / "extract_loss.py")


def run(stdin: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, SCRIPT], check=False, input=stdin, capture_output=True, text=True, timeout=30
    )


def test_converts_valid_lines():
    out = run("step=1 loss=2.5 lr=3e-4\nstep=2 loss=2.25\n")
    assert out.returncode == 0
    assert out.stdout == "1\t2.5\n2\t2.25\n"


def test_stdout_holds_only_results():
    log = "step=1 loss=2.5\nwarming up\nstep=3 loss=abc\nstep=4 loss=nan\nstep=5 loss=1.5\n"
    out = run(log)
    assert out.returncode == 0, "bad lines are skipped, not fatal"
    assert out.stdout == "1\t2.5\n5\t1.5\n", "warnings and the summary must not go to stdout"
    assert "line 2" in out.stderr and "line 3" in out.stderr and "line 4" in out.stderr
    assert "parsed 2 lines, skipped 3" in out.stderr


def test_blank_lines_are_ignored():
    out = run("\nstep=1 loss=1.0\n\n")
    assert out.stdout == "1\t1.0\n" and "skipped 0" in out.stderr


def test_streams_line_by_line_through_a_pipe():
    proc = subprocess.Popen(
        [sys.executable, SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    lines: queue.Queue[str] = queue.Queue()
    reader = threading.Thread(target=lambda: [lines.put(line) for line in proc.stdout], daemon=True)
    reader.start()
    try:
        for step in (1, 2, 3):
            proc.stdin.write(f"step={step} loss=0.{step}\n")
            proc.stdin.flush()
            try:
                got = lines.get(timeout=5)
            except queue.Empty:
                raise AssertionError(
                    f"no output for step {step} while stdin stays open: read line by line and flush each result"
                ) from None
            assert got == f"{step}\t0.{step}\n"
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    assert proc.returncode == 0


def test_reader_leaving_early_is_not_an_error(tmp_path):
    big = tmp_path / "train.log"
    big.write_text("".join(f"step={i} loss=1.0\n" for i in range(300_000)))
    with big.open() as stdin:
        proc = subprocess.Popen(
            [sys.executable, SCRIPT], stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        first = proc.stdout.readline()
        proc.stdout.close()  # like `| head -1`
        _, err = proc.communicate(timeout=30)
    assert first == "0\t1.0\n"
    assert "Traceback" not in err, f"a closed pipe must not print a traceback:\n{err[-500:]}"
    assert "BrokenPipeError" not in err and "Exception ignored" not in err, (
        f"the final flush at exit failed: point stdout at os.devnull before exiting\n{err[-500:]}"
    )
