from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import pytest

from app.domain.errors import ContentError, InvalidInput
from app.domain.execution import TestCaseResult
from app.execution.base import RunOptions
from app.execution.cpp_runner import CppRunner, parse_results
from app.execution.process import OUTPUT_LIMIT_CHARS, TRUNCATION_NOTICE, ProcessLimits, run_process
from app.execution.python_runner import PythonRunner
from app.execution.registry import default_registry
from app.execution.workspace import MAX_FILE_BYTES, safe_join, workspace, write_files

OPTIONS = RunOptions(timeout_s=20)
needs_gpp = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


def python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


class TestProcess:
    def test_captures_output_and_exit_code(self, tmp_path: Path) -> None:
        result = run_process(
            python("import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"), tmp_path, ProcessLimits(10)
        )
        assert (result.returncode, result.stdout, result.stderr, result.timed_out) == (3, "out\n", "err\n", False)

    def test_timeout_kills_the_whole_process_tree(self, tmp_path: Path) -> None:
        marker = tmp_path / "child-survived"
        child = f"import time; time.sleep(1.5); open({str(marker)!r}, 'w').write('x')"
        parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
        result = run_process(python(parent), tmp_path, ProcessLimits(0.5))
        assert result.timed_out
        assert result.duration_ms < 5_000
        time.sleep(2)  # longer than the child would have needed to write the marker
        assert not marker.exists()

    def test_children_left_behind_by_a_finished_parent_are_killed(self, tmp_path: Path) -> None:
        marker = tmp_path / "orphan-survived"
        child = f"import time; time.sleep(1.5); open({str(marker)!r}, 'w').write('x')"
        parent = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"
        result = run_process(python(parent), tmp_path, ProcessLimits(10))
        assert result.returncode == 0
        assert not result.timed_out
        time.sleep(2)
        assert not marker.exists()

    def test_output_is_truncated(self, tmp_path: Path) -> None:
        result = run_process(python(f"print('x' * {OUTPUT_LIMIT_CHARS * 2})"), tmp_path, ProcessLimits(10))
        assert result.stdout.endswith(TRUNCATION_NOTICE)
        assert len(result.stdout) == OUTPUT_LIMIT_CHARS + len(TRUNCATION_NOTICE)

    def test_stdin_is_closed(self, tmp_path: Path) -> None:
        result = run_process(python("import sys; print(repr(sys.stdin.read()))"), tmp_path, ProcessLimits(10))
        assert result.stdout.strip() == "''"

    def test_rlimits_are_applied_to_the_child(self, tmp_path: Path) -> None:
        code = "import resource as r; print(r.getrlimit(r.RLIMIT_CPU)[0], r.getrlimit(r.RLIMIT_CORE)[0])"
        result = run_process(python(code), tmp_path, ProcessLimits(5))
        assert result.stdout.split() == [str(ProcessLimits(5).cpu_s), "0"]

    def test_missing_executable_is_reported_not_raised(self, tmp_path: Path) -> None:
        assert run_process(["definitely-not-a-command"], tmp_path, ProcessLimits(5)).returncode == 127


class TestWorkspace:
    @pytest.mark.parametrize("bad", ["../x", "/etc/passwd", "a/../../x", "", "a\\b", "."])
    def test_safe_join_rejects_escapes(self, tmp_path: Path, bad: str) -> None:
        with pytest.raises(InvalidInput):
            safe_join(tmp_path, bad)

    def test_safe_join_rejects_symlink_escape(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        (root / "link").symlink_to(tmp_path)
        with pytest.raises(InvalidInput):
            safe_join(root, "link/outside.txt")

    def test_file_size_limit(self, tmp_path: Path) -> None:
        with pytest.raises(InvalidInput, match="too large"):
            write_files(tmp_path, {"big.txt": "x" * (MAX_FILE_BYTES + 1)})

    def test_later_layers_win_and_directory_is_removed(self, tmp_path: Path) -> None:
        with workspace(tmp_path, [{"tests/t.py": "real"}, {"tests/t.py": "fake"}, {"tests/t.py": "real"}]) as root:
            assert (root / "tests/t.py").read_text() == "real"
            assert root.name.startswith("run-")
        assert not root.exists()

    def test_directory_is_removed_on_error(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError), workspace(tmp_path, [{"a.txt": "a"}]) as root:
            raise RuntimeError
        assert not root.exists()


class TestPythonRunner:
    runner = PythonRunner(sys.executable)

    def _check(self, tmp_path: Path, files: dict[str, str]) -> object:
        with workspace(tmp_path, [files]) as root:
            return self.runner.test(root, None, OPTIONS)

    def test_reports_each_test_case(self, tmp_path: Path) -> None:
        tests = (
            "from m import f\ndef test_ok():\n    assert f() == 1\ndef test_bad():\n    assert f() == 2, 'expected 2'\n"
        )
        with workspace(tmp_path, [{"m.py": "def f():\n    return 1\n", "tests/test_m.py": tests}]) as root:
            report = self.runner.test(root, None, OPTIONS)
        assert not report.passed
        assert {(t.name, t.passed) for t in report.tests} == {("test_ok", True), ("test_bad", False)}
        assert "expected 2" in next(t.message for t in report.tests if not t.passed)

    def test_syntax_error_in_tests_is_a_failure(self, tmp_path: Path) -> None:
        with workspace(tmp_path, [{"tests/test_x.py": "def test_x(:\n"}]) as root:
            report = self.runner.test(root, None, OPTIONS)
        assert not report.passed

    def test_run_executes_entry(self, tmp_path: Path) -> None:
        with workspace(tmp_path, [{"main.py": "print(6 * 7)"}]) as root:
            assert self.runner.run(root, "main.py", OPTIONS).stdout == "42\n"


@needs_gpp
class TestCppRunner:
    runner = CppRunner("g++")
    TEST = (
        '#include <cstdio>\n#include "add.hpp"\n'
        "int main() {\n"
        '  std::printf(add(2, 3) == 5 ? "[PASS] adds\\n" : "[FAIL] adds: expected 5\\n");\n'
        '  std::printf(add(-1, 1) == 0 ? "[PASS] cancels\\n" : "[FAIL] cancels: expected 0\\n");\n}\n'
    )

    def test_pass_and_fail_lines(self, tmp_path: Path) -> None:
        with workspace(
            tmp_path, [{"add.hpp": "int add(int a, int b) { return a * b; }", "tests/test_main.cpp": self.TEST}]
        ) as root:
            report = self.runner.test(root, None, OPTIONS)
        assert not report.passed
        assert [(t.name, t.passed, t.message) for t in report.tests] == [
            ("adds", False, "expected 5"),
            ("cancels", False, "expected 0"),
        ]

    def test_correct_solution_passes(self, tmp_path: Path) -> None:
        with workspace(
            tmp_path, [{"add.hpp": "int add(int a, int b) { return a + b; }", "tests/test_main.cpp": self.TEST}]
        ) as root:
            assert self.runner.test(root, None, OPTIONS).passed

    def test_crash_after_passing_lines_fails(self, tmp_path: Path) -> None:
        crashing = (
            "#include <cstdio>\n#include <cstdlib>\n"
            'int main() {\n  std::printf("[PASS] first\\n");\n  std::fflush(stdout);\n  std::abort();\n}\n'
        )
        with workspace(tmp_path, [{"tests/test_main.cpp": crashing}]) as root:
            report = self.runner.test(root, None, OPTIONS)
        assert not report.passed
        assert report.tests[0] == TestCaseResult(name="first", passed=True)
        crash = report.tests[-1]
        assert not crash.passed
        assert "signal 6" in crash.message

    def test_nonzero_exit_fails(self, tmp_path: Path) -> None:
        exiting = '#include <cstdio>\nint main() {\n  std::printf("[PASS] only\\n");\n  return 3;\n}\n'
        with workspace(tmp_path, [{"tests/test_main.cpp": exiting}]) as root:
            report = self.runner.test(root, None, OPTIONS)
        assert not report.passed
        assert "code 3" in report.tests[-1].message

    def test_build_error(self, tmp_path: Path) -> None:
        with workspace(tmp_path, [{"add.hpp": "int add(", "tests/test_main.cpp": self.TEST}]) as root:
            report = self.runner.test(root, None, OPTIONS)
        assert report.build_error
        assert report.tests == ()
        assert not report.passed

    def test_run(self, tmp_path: Path) -> None:
        with workspace(tmp_path, [{"main.cpp": '#include <cstdio>\nint main(){ std::puts("hi"); }'}]) as root:
            assert self.runner.run(root, "main.cpp", OPTIONS).stdout == "hi\n"


def test_parse_results_ignores_noise() -> None:
    results = parse_results("log line\n[PASS] a\n[FAIL] b: off by one\n")
    assert [(r.name, r.passed, r.message) for r in results] == [("a", True, ""), ("b", False, "off by one")]


def test_unknown_runner_is_a_content_error() -> None:
    with pytest.raises(ContentError):
        default_registry(sys.executable, "g++").get("rust")
