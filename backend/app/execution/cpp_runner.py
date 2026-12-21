"""C++: compile with g++, then run. Tests print one `[PASS] name` or `[FAIL] name: reason` line per case."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from app.domain.execution import CheckReport, ProcessResult, TestCaseResult
from app.execution.base import RunOptions
from app.execution.process import ProcessLimits, run_process
from app.execution.workspace import safe_join

DEFAULT_TEST_ENTRY: Final = "tests/test_main.cpp"
ABNORMAL_EXIT_TEST: Final = "test program exit"
BASE_FLAGS: Final = ("-std=c++20", "-O2", "-pthread", "-I.")
# Heavy template code can take longer to compile than the program is allowed to run.
MIN_COMPILE_TIMEOUT_S: Final = 30.0
_RESULT_LINE: Final = re.compile(r"^\[(PASS|FAIL)\]\s+([^:\n]+?)\s*(?::\s*(.*))?$", re.MULTILINE)


class CppRunner:
    name: Final = "cpp"

    def __init__(self, compiler: str) -> None:
        self._compiler = compiler

    def run(self, workdir: Path, entry: str, options: RunOptions) -> ProcessResult:
        build = self._compile(workdir, entry, "program", options)
        if build.returncode != 0:
            return build
        return run_process(["./program"], workdir, ProcessLimits(options.timeout_s))

    def test(self, workdir: Path, test_entry: str | None, options: RunOptions) -> CheckReport:
        build = self._compile(workdir, test_entry or DEFAULT_TEST_ENTRY, "test_program", options)
        if build.returncode != 0:
            return CheckReport.build((), build, build_error=build.stderr or build.stdout or "compilation failed")
        process = run_process(["./test_program"], workdir, ProcessLimits(options.timeout_s))
        return CheckReport.build((*parse_results(process.stdout), *_abnormal_exit(process)), process)

    def _compile(self, workdir: Path, source: str, output: str, options: RunOptions) -> ProcessResult:
        safe_join(workdir, source)
        command = [self._compiler, *BASE_FLAGS, *options.flags, source, "-o", output]
        return run_process(command, workdir, ProcessLimits(max(options.timeout_s, MIN_COMPILE_TIMEOUT_S)))


def _abnormal_exit(process: ProcessResult) -> tuple[TestCaseResult, ...]:
    """A test program that crashes or exits non-zero fails, even if it printed [PASS] lines before stopping."""
    if process.timed_out or process.returncode == 0:
        return ()
    how = f"signal {-process.returncode}" if process.returncode < 0 else f"code {process.returncode}"
    return (TestCaseResult(name=ABNORMAL_EXIT_TEST, passed=False, message=f"the test program stopped with {how}"),)


def parse_results(stdout: str) -> tuple[TestCaseResult, ...]:
    return tuple(
        TestCaseResult(name=match[2], passed=match[1] == "PASS", message=(match[3] or "").strip())
        for match in _RESULT_LINE.finditer(stdout)
    )
