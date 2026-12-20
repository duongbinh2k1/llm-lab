"""The contract every code runner implements (docs/05-execution-security.md, "Runner")."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.domain.execution import CheckReport, ProcessResult


@dataclass(frozen=True)
class RunOptions:
    timeout_s: float
    flags: tuple[str, ...] = ()


class Runner(Protocol):
    @property
    def name(self) -> str: ...

    def run(self, workdir: Path, entry: str, options: RunOptions) -> ProcessResult:
        """Run the learner's program (the Run button)."""
        ...

    def test(self, workdir: Path, test_entry: str | None, options: RunOptions) -> CheckReport:
        """Run the hidden tests against the learner's code (the Check button)."""
        ...
