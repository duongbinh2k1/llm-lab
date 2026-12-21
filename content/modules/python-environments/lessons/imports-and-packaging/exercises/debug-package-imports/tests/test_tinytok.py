"""Use tinytok as its users do: from another directory, through PYTHONPATH, in a fresh interpreter."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "tinytok"
WORDS = (PACKAGE / "data" / "vocab.txt").read_text(encoding="utf-8").split()


def python(*args: str, cwd: Path, path: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env["PYTHONPATH"] = str(path)
    return subprocess.run(
        [sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=30, check=False
    )


def ok(result: subprocess.CompletedProcess[str]) -> str:
    error = result.stderr.strip().splitlines()
    assert result.returncode == 0, f"exit {result.returncode}: {error[-1] if error else '(no stderr)'}"
    return result.stdout


def test_import_package_from_elsewhere(tmp_path):
    ok(python("-c", "import tinytok", cwd=tmp_path))


def test_import_submodule_first(tmp_path):
    ok(python("-c", "import tinytok.vocab; import tinytok.cli", cwd=tmp_path))


def test_import_prints_nothing(tmp_path):
    result = python("-c", "import tinytok, tinytok.cli", cwd=tmp_path)
    assert ok(result) == "", "importing a library must not write to stdout"
    assert result.stderr == ""


def test_cli_as_module(tmp_path):
    expected = " ".join(str(WORDS.index(word)) for word in ("the", "model", "is", "training"))
    result = python("-m", "tinytok.cli", "The model is training", cwd=tmp_path)
    assert ok(result).strip() == expected
    assert result.stderr == "", "a CLI that succeeds writes nothing to stderr"


def test_imports_leave_sys_path_alone(tmp_path):
    code = (
        "import sys\n"
        "before = list(sys.path)\n"
        "import tinytok, tinytok.cli\n"
        "print(sys.path == before, 'vocab' in sys.modules)\n"
    )
    assert ok(python("-c", code, cwd=tmp_path)).split() == ["True", "False"], (
        "import tinytok.vocab as part of the package; do not add tinytok/ to sys.path"
    )


def test_cli_info(tmp_path):
    assert ok(python("-m", "tinytok.cli", "--info", cwd=tmp_path)).strip() == f"tinytok 0.1.0: {len(WORDS)} words"


def test_unknown_words_and_round_trip(tmp_path):
    code = (
        "import tinytok\n"
        "ids = tinytok.encode('Loss goes UP')\n"
        "print(ids)\n"
        "print(tinytok.decode(tinytok.encode('loss goes down')))\n"
        "print(tinytok.__version__)\n"
    )
    result = python("-c", code, cwd=tmp_path)
    lines = ok(result).splitlines()
    assert result.stderr == ""
    assert lines == [str([WORDS.index("loss"), WORDS.index("goes"), WORDS.index("<unk>")]), "loss goes down", "0.1.0"]


def test_vocabulary_is_found_next_to_the_package_not_the_working_directory(tmp_path):
    decoy = tmp_path / "tinytok" / "data"
    decoy.mkdir(parents=True)
    (decoy / "vocab.txt").write_text("<unk>\nthe\nmodel\n", encoding="utf-8")
    expected = str(WORDS.index("training"))
    assert ok(python("-m", "tinytok.cli", "training", cwd=tmp_path)).strip() == expected, (
        "tinytok read the vocab.txt of the current directory"
    )


def test_import_does_not_read_the_vocabulary(tmp_path):
    installed = tmp_path / "site"
    shutil.copytree(PACKAGE, installed / "tinytok", ignore=shutil.ignore_patterns("__pycache__"))
    (installed / "tinytok" / "data" / "vocab.txt").unlink()
    work = tmp_path / "work"
    work.mkdir()
    ok(python("-c", "import tinytok, tinytok.cli", cwd=work, path=installed))
    failed = python("-c", "import tinytok; tinytok.encode('the')", cwd=work, path=installed)
    assert failed.returncode != 0, "with vocab.txt removed, encode() should fail when it first needs the file"


def test_vocabulary_is_read_once(tmp_path):
    code = (
        "import sys\n"
        "opened = []\n"
        "sys.addaudithook(lambda event, args: event == 'open' and str(args[0]).endswith('vocab.txt') and opened.append(1))\n"
        "import tinytok\n"
        "for _ in range(50):\n"
        "    tinytok.decode(tinytok.encode('the model is training'))\n"
        "    tinytok.describe()\n"
        "print(len(opened))\n"
    )
    assert ok(python("-c", code, cwd=tmp_path)).strip() == "1", "read vocab.txt once, on first use, then keep it"


@pytest.mark.parametrize("name", ["__init__.py", "_version.py", "vocab.py", "cli.py"])
def test_no_sys_path_hacks(name):
    source = (PACKAGE / name).read_text(encoding="utf-8")
    assert "sys.path" not in source and "PYTHONPATH" not in source, f"{name}: fix the imports, not sys.path"


def test_vocab_file_unchanged():
    assert WORDS == ["<unk>", "hello", "world", "the", "model", "is", "training", "loss", "goes", "down"]
