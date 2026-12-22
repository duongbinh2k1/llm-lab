"""Inspects the machine the lab runs on: CPU, RAM, GPUs, PyTorch and toolchain versions, and live GPU load."""

from __future__ import annotations

import logging
import os
import platform
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from app.domain.views import GpuInfo, GpuStats, SystemView
from app.execution.cgroup import CGROUP_ROOT, SELF_CGROUP, read_limits
from app.execution.process import ProcessLimits, run_process

_PROBE_LIMITS: Final = ProcessLimits(timeout_s=10)
_TOOLS: Final = {"g++": "--version", "nvcc": "--version", "cmake": "--version"}
# A subprocess keeps the multi-second torch import (and any CUDA init) out of the server process.
_TORCH_SCRIPT: Final = "import torch; print(torch.__version__); print(torch.version.cuda or '')"
# `name` goes last: it is the only free-text field, so a comma in it cannot shift the others.
_GPU_INFO_FIELDS: Final = ("memory.total", "driver_version", "name")
_GPU_STATS_FIELDS: Final = (
    "index",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "name",
)
_MIB: Final = 1024 * 1024

_log = logging.getLogger(__name__)


class SystemProbe:
    def __init__(
        self, python: str, cwd: Path, cgroup_root: Path = CGROUP_ROOT, self_cgroup: Path = SELF_CGROUP
    ) -> None:
        self._python = python
        self._cwd = cwd
        self._cgroup_root = cgroup_root
        self._self_cgroup = self_cgroup

    def snapshot(self) -> SystemView:
        torch_version, torch_cuda = self._torch()
        limits = read_limits(self._cgroup_root, self._self_cgroup)
        return SystemView(
            python=platform.python_version(),
            platform=platform.platform(),
            cpu_count=os.cpu_count(),
            cpu_limit=limits.cpus,
            memory_total_mb=_memory_total_mb(),
            memory_limit_mb=None if limits.memory_bytes is None else limits.memory_bytes // _MIB,
            gpus=tuple(_gpu_info(row) for row in self._nvidia_smi(_GPU_INFO_FIELDS)),
            torch=torch_version,
            torch_cuda=torch_cuda,
            tools={tool: self._tool_version(tool, flag) for tool, flag in _TOOLS.items()},
        )

    def gpu_stats(self) -> tuple[GpuStats, ...]:
        """One `nvidia-smi` query (tens of ms), cheap enough to poll every few seconds."""
        return tuple(_gpu_stats(row) for row in self._nvidia_smi(_GPU_STATS_FIELDS) if row[0].isdigit())

    def _output(self, command: list[str]) -> str | None:
        result = run_process(command, self._cwd, _PROBE_LIMITS)
        return result.stdout if result.returncode == 0 and not result.timed_out else None

    def _nvidia_smi(self, fields: Sequence[str]) -> list[list[str]]:
        """Rows of `fields`, one per GPU; none when `nvidia-smi` is missing or fails (logged: a GPU went away)."""
        if shutil.which("nvidia-smi") is None:
            return []
        output = self._output(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
        if output is None:
            _log.warning("nvidia-smi failed or timed out")
            return []
        lines = [line for line in output.splitlines() if line.strip()]
        rows = [[part.strip() for part in line.split(",", len(fields) - 1)] for line in lines]
        return [row for row in rows if len(row) == len(fields)]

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


def _gpu_info(row: list[str]) -> GpuInfo:
    memory, driver, name = row
    return GpuInfo(name=name, memory_total_mb=_int(memory), driver_version=driver or None)


def _gpu_stats(row: list[str]) -> GpuStats:
    index, utilization, used, total, temperature, power, power_limit, name = row
    return GpuStats(
        index=int(index),
        name=name,
        utilization_percent=_int(utilization),
        memory_used_mb=_int(used),
        memory_total_mb=_int(total),
        temperature_c=_int(temperature),
        power_w=_float(power),
        power_limit_w=_float(power_limit),
    )


def _int(value: str) -> int | None:
    """`nvidia-smi` prints "[N/A]" or "[Not Supported]" for a field the GPU or driver does not report."""
    return int(value) if value.isdigit() else None


def _float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _memory_total_mb() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // _MIB
    except (ValueError, OSError):
        return None
