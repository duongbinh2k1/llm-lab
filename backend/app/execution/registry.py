"""Code runners, looked up by the `runner` field of exercise.yaml. Adding a language = one runner + one line."""

from __future__ import annotations

from collections.abc import Iterable

from app.domain.errors import ContentError
from app.execution.base import Runner
from app.execution.cpp_runner import CppRunner
from app.execution.cuda_runner import CudaRunner
from app.execution.python_runner import PythonRunner


class RunnerRegistry:
    def __init__(self, runners: Iterable[Runner]) -> None:
        self._runners: dict[str, Runner] = {}
        for runner in runners:
            if runner.name in self._runners:
                raise ValueError(f"runner '{runner.name}' registered twice")
            self._runners[runner.name] = runner

    def get(self, name: str) -> Runner:
        # Runners are named in exercise.yaml; user-chosen languages are validated before this lookup.
        try:
            return self._runners[name]
        except KeyError:
            raise ContentError(f"unsupported runner: {name!r}") from None

    def names(self) -> tuple[str, ...]:
        return tuple(self._runners)

    def gpu_names(self) -> tuple[str, ...]:
        return tuple(name for name, runner in self._runners.items() if runner.needs_gpu)


def default_registry(python: str, cpp_compiler: str, cuda_compiler: str) -> RunnerRegistry:
    return RunnerRegistry([PythonRunner(python), CppRunner(cpp_compiler), CudaRunner(cuda_compiler)])
