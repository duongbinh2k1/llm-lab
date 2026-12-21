import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "summarize.sh"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(SCRIPT), *args], check=False, capture_output=True, text=True, timeout=30)


def write_logs(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def test_plain_names(tmp_path):
    logs = write_logs(
        tmp_path / "logs",
        {"a.log": "step=1 loss=2.5\nstep=2 loss=1.25\nstep=2 val_loss=0.5\n", "b.log": "step=1 loss=3\n"},
    )
    result = run(str(logs))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "a.log\t2\t1.25\nb.log\t1\t3\n"


def test_file_names_with_spaces(tmp_path):
    logs = write_logs(tmp_path / "logs", {"lr 3e-4.log": "step=1 loss=2.4\nstep=2 loss=1.8\n", "z.log": "loss=1\n"})
    result = run(str(logs))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "lr 3e-4.log\t2\t1.8\nz.log\t1\t1\n"


def test_directory_name_with_spaces(tmp_path):
    logs = write_logs(tmp_path / "my runs", {"a.log": "loss=0.5\n"})
    result = run(str(logs))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "a.log\t1\t0.5\n"


def test_log_without_loss_lines(tmp_path):
    logs = write_logs(tmp_path / "logs", {"crashed.log": "starting\nCUDA out of memory\n", "ok.log": "loss=2\n"})
    result = run(str(logs))
    assert result.returncode == 0, f"a log with no loss= line is not an error (grep -c exits 1 there)\n{result.stderr}"
    assert result.stdout == "crashed.log\t0\tNA\nok.log\t1\t2\n"


def test_only_log_files_and_no_subdirectories(tmp_path):
    logs = write_logs(tmp_path / "logs", {"a.log": "loss=1\n", "notes.txt": "loss=0\n", "a.log.bak": "loss=0\n"})
    (logs / "old.log").mkdir()
    result = run(str(logs))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "a.log\t1\t1\n"


def test_directory_without_logs(tmp_path):
    logs = write_logs(tmp_path / "empty", {"readme.txt": "nothing\n"})
    result = run(str(logs))
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_missing_directory_is_an_error(tmp_path):
    result = run(str(tmp_path / "no such dir"))
    assert result.returncode != 0, "a missing directory must make the script fail"
    assert result.stdout == "", "the error message belongs on stderr"
    assert "no such directory" in result.stderr


@pytest.mark.parametrize("args", [(), ("a", "b")])
def test_usage(args):
    result = run(*args)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage" in result.stderr.lower()


def test_strict_mode_is_on():
    lines = [line.split("#", 1)[0].strip() for line in SCRIPT.read_text().splitlines()]
    code = [line for line in lines if line and not line.startswith("#!")]
    assert code, "the script is empty"
    flags = re.fullmatch(r"set\s+(.*)", code[0])
    assert flags is not None, "the first command of the script must be `set -euo pipefail`"
    words = flags.group(1).split()
    letters = "".join(w[1:] for w in words if re.fullmatch(r"-[a-z]+", w))
    assert "e" in letters and "u" in letters, "enable -e and -u"
    assert "pipefail" in words, "enable -o pipefail"
    for line in code[1:]:
        assert not re.match(r"set\s+\+", line), f"strict mode must stay on; found `{line}`"
