"""Inspects the machine the lab runs on: CPU, RAM, GPUs, PyTorch and toolchain versions."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Final

from app.domain.views import GpuInfo, SystemView
from app.execution.process import ProcessLimits, run_process

_PROBE_LIMITS: Final = ProcessLimits(timeout_s=10)
_TOOLS: Final = {"g++": "--version", "nvcc": "--version", "cmake": "--version"}
# A subprocess keeps the multi-second torch import (and any CUDA init) out of the server process.
_TORCH_SCRIPT: Final = "import torch; print(torch.__version__); print(torch.version.cuda or '')"


class SystemProbe:
    def __init__(self, python: str, cwd: Path) -> None:
        self._python = python
        self._cwd = cwd

    def snapshot(self) -> SystemView:
        torch_version, torch_cuda = self._torch()
        return SystemView(
            python=platform.python_version(),
            platform=platform.platform(),
            cpu_count=os.cpu_count(),
            memory_total_mb=_memory_total_mb(),
            gpus=self._gpus(),
            torch=torch_version,
            torch_cuda=torch_cuda,
            tools={tool: self._tool_version(tool, flag) for tool, flag in _TOOLS.items()},
        )

    def _output(self, command: list[str]) -> str | None:
        result = run_process(command, self._cwd, _PROBE_LIMITS)
        return result.stdout if result.returncode == 0 and not result.timed_out else None

    def _tool_version(self, tool: str, flag: str) -> str | None:
        if shutil.which(tool) is None:
            return None
        output = self._output([tool, flag])
        lines = [line for line in (output or "").splitlines() if line.strip()]
        return lines[-1 if tool == "nvcc" else 0].strip() if lines else None

    def _torch(self) -> tuple[str | None, str | None]:
        output = self._output([self._python, "-c", _TORCH_SCRIPT])
        if output is None:
            return None, None
        version, _, cuda = output.strip().partition("\n")
        return version or None, cuda.strip() or None

    def _gpus(self) -> tuple[GpuInfo, ...]:
        if shutil.which("nvidia-smi") is None:
            return ()
        query = "--query-gpu=name,memory.total,driver_version"
        output = self._output(["nvidia-smi", query, "--format=csv,noheader,nounits"])
        return tuple(_gpu(line) for line in (output or "").splitlines() if line.strip())


def _gpu(line: str) -> GpuInfo:
    name, memory, driver = ([*(part.strip() for part in line.split(",")), "", ""])[:3]
    return GpuInfo(name=name, memory_total_mb=int(memory) if memory.isdigit() else None, driver_version=driver or None)


def _memory_total_mb() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (1024 * 1024)
    except (ValueError, OSError):
        return None
