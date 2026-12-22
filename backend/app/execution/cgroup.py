"""The CPU and memory caps the container engine put on this process (cgroup v2).

Inside a container `os.cpu_count()` and `/proc/meminfo` describe the whole VM, not what the lab may use
(`--cpus`, `--memory` in container/lab.sh). The caps live in the cgroup files instead. A cap may sit on any
ancestor of the process's own cgroup, so the effective one is the tightest along the path to the root.
Without cgroup v2 (macOS, cgroup v1 hosts) both are unknown.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

CGROUP_ROOT: Final = Path("/sys/fs/cgroup")
SELF_CGROUP: Final = Path("/proc/self/cgroup")


@dataclass(frozen=True)
class CgroupLimits:
    cpus: float | None
    memory_bytes: int | None


def read_limits(root: Path = CGROUP_ROOT, self_cgroup: Path = SELF_CGROUP) -> CgroupLimits:
    directories = _own_cgroup_and_ancestors(root, self_cgroup)
    cpus = [cpu for d in directories if (cpu := parse_cpu_max(_read(d / "cpu.max"))) is not None]
    memory = [mem for d in directories if (mem := parse_memory_max(_read(d / "memory.max"))) is not None]
    return CgroupLimits(cpus=min(cpus, default=None), memory_bytes=min(memory, default=None))


def parse_cpu_max(text: str | None) -> float | None:
    """`cpu.max` is "<quota> <period>" in microseconds, or "max <period>" without a cap."""
    match (text or "").split():
        case [quota, period] if quota.isdigit() and period.isdigit() and int(quota) > 0 and int(period) > 0:
            return int(quota) / int(period)
        case _:
            return None


def parse_memory_max(text: str | None) -> int | None:
    """`memory.max` is a byte count, or "max" without a cap."""
    value = (text or "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


def _own_cgroup_and_ancestors(root: Path, self_cgroup: Path) -> list[Path]:
    """The unified hierarchy's line in /proc/self/cgroup is "0::<path>"; in a container it is usually "0::/"."""
    text = _read(self_cgroup)
    if text is None:
        return []
    paths = [line[3:] for line in text.splitlines() if line.startswith("0::")]
    if not paths:
        return []
    parts = [part for part in paths[0].split("/") if part and part != ".."]
    return [root.joinpath(*parts[:depth]) for depth in range(len(parts), -1, -1)]


def _read(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None
