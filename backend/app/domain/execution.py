"""Results of running learner code. Shared by the execution layer, services and the API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True)


class ProcessResult(_Model):
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool


class TestCaseResult(_Model):
    __test__ = False  # not a pytest class

    name: str
    passed: bool
    message: str = ""


class CheckReport(_Model):
    passed: bool
    tests: tuple[TestCaseResult, ...]
    build_error: str | None = None
    process: ProcessResult | None = None

    @classmethod
    def build(
        cls,
        tests: tuple[TestCaseResult, ...],
        process: ProcessResult | None,
        build_error: str | None = None,
    ) -> CheckReport:
        """An exercise passes only if at least one test ran, every test passed and nothing timed out.

        "No tests" is a failure so that a syntax error in a test file is never mistaken for a pass.
        """
        timed_out = process is not None and process.timed_out
        passed = build_error is None and bool(tests) and all(t.passed for t in tests) and not timed_out
        return cls(passed=passed, tests=tests, build_error=build_error, process=process)
