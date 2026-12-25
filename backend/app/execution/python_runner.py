"""Python: `python <entry>` to run, pytest with a JUnit XML report to check."""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

from app.domain.execution import CheckReport, ProcessResult, TestCaseResult
from app.execution.base import RunOptions
from app.execution.process import ProcessLimits, run_process
from app.execution.workspace import safe_join

DEFAULT_TEST_TARGET: Final = "tests"
_MESSAGE_LIMIT: Final = 2_000


class PythonRunner:
    name: Final = "python"
    needs_gpu: Final = False  # some exercises do (Triton); each says so itself

    def __init__(self, interpreter: str) -> None:
        self._interpreter = interpreter

    def run(self, workdir: Path, entry: str, options: RunOptions) -> ProcessResult:
        safe_join(workdir, entry)
        return run_process([self._interpreter, entry], workdir, ProcessLimits(options.timeout_s))

    def test(self, workdir: Path, test_entry: str | None, options: RunOptions) -> CheckReport:
        target = test_entry or DEFAULT_TEST_TARGET
        safe_join(workdir, target)
        # Outside the workdir, so no learner *file* can pre-place a fake report. Code that deliberately cheats at
        # runtime still could; that is out of scope: the learner is the owner (docs/05, threat model).
        with tempfile.TemporaryDirectory(prefix="junit-") as report_dir:
            report = Path(report_dir) / "report.xml"
            command = [
                self._interpreter, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                f"--junitxml={report}", "--rootdir", ".", target,
            ]  # fmt: skip
            process = run_process(command, workdir, ProcessLimits(options.timeout_s))
            tests = parse_junit(report) if report.is_file() else ()
        return CheckReport.build(tests, process)


def parse_junit(report: Path) -> tuple[TestCaseResult, ...]:
    try:
        root = ET.parse(report).getroot()  # noqa: S314 - written by pytest in a run we started, outside the workdir
    except ET.ParseError:
        return ()
    return tuple(_case(case) for case in root.iter("testcase"))


def _case(case: ET.Element) -> TestCaseResult:
    name = case.get("name", "?")
    for tag in ("failure", "error", "skipped"):
        problem = case.find(tag)
        if problem is not None:
            message = problem.get("message") or (problem.text or "").strip() or tag
            return TestCaseResult(name=name, passed=False, message=message[:_MESSAGE_LIMIT])
    return TestCaseResult(name=name, passed=True)
