"""Every path and tunable, read from `LAB_*` environment variables. Nothing else reads the environment."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
DEFAULT_RUN_TIMEOUT_S: Final = 20.0
DEFAULT_MAX_CONCURRENT_RUNS: Final = 2
DEFAULT_SHELL: Final = "/bin/bash"
DEFAULT_MAX_TERMINALS: Final = 4


@dataclass(frozen=True)
class Settings:
    content_dir: Path
    data_dir: Path
    workspace_dir: Path
    frontend_dist: Path
    run_timeout_s: float = DEFAULT_RUN_TIMEOUT_S
    python_executable: str = sys.executable
    cpp_compiler: str = "g++"
    cuda_compiler: str = "nvcc"
    allowed_origins: tuple[str, ...] = ()  # extra browser origins, e.g. the Vite dev server
    max_concurrent_runs: int = DEFAULT_MAX_CONCURRENT_RUNS
    shell: str = DEFAULT_SHELL  # what the Lab terminal runs
    max_terminals: int = DEFAULT_MAX_TERMINALS  # open terminals at once; each is a shell and its jobs

    @property
    def database_path(self) -> Path:
        return self.data_dir / "lab.sqlite3"

    @property
    def runs_dir(self) -> Path:
        return self.workspace_dir / ".runs"

    @property
    def widgets_dir(self) -> Path:
        """Each widget is a folder here (docs/09 §6); verify_content checks `:::widget` names against it."""
        return REPO_ROOT / "frontend" / "src" / "features" / "widgets"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> Settings:
        def path(name: str, default: Path) -> Path:
            return Path(environ.get(name) or default).expanduser().resolve()

        return cls(
            content_dir=path("LAB_CONTENT_DIR", REPO_ROOT / "content"),
            data_dir=path("LAB_DATA_DIR", REPO_ROOT / "data"),
            workspace_dir=path("LAB_WORKSPACE_DIR", REPO_ROOT / "workspace"),
            frontend_dist=path("LAB_FRONTEND_DIST", REPO_ROOT / "frontend" / "dist"),
            run_timeout_s=_positive_float(environ, "LAB_RUN_TIMEOUT_S", DEFAULT_RUN_TIMEOUT_S),
            allowed_origins=tuple(o.strip() for o in environ.get("LAB_ALLOWED_ORIGINS", "").split(",") if o.strip()),
            max_concurrent_runs=_positive_int(environ, "LAB_MAX_CONCURRENT_RUNS", DEFAULT_MAX_CONCURRENT_RUNS),
            shell=environ.get("LAB_SHELL") or DEFAULT_SHELL,
            max_terminals=_positive_int(environ, "LAB_MAX_TERMINALS", DEFAULT_MAX_TERMINALS),
        )


def _positive_float(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _positive_int(environ: Mapping[str, str], name: str, default: int) -> int:
    value = _positive_float(environ, name, default)
    if not value.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value}")
    return int(value)
