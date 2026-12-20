"""Temporary run directories.

Layers are written in order, so a later layer wins. Callers pass starter, then learner files, then hidden
tests LAST: learner code can then never overwrite or fake a test (ADR-005).
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Final

from app.domain.errors import InvalidInput

MAX_FILE_BYTES: Final = 512 * 1024

FileLayer = Mapping[str, str]


def safe_join(root: Path, relative: str) -> Path:
    """`root / relative`, refusing absolute paths, `..`, and symlinks that lead outside `root`."""
    pure = PurePosixPath(relative)
    if not relative or "\\" in relative or pure.is_absolute() or ".." in pure.parts or "\0" in relative:
        raise InvalidInput(f"illegal file path: {relative!r}")
    resolved_root = root.resolve()
    target = (resolved_root / pure).resolve()
    if not target.is_relative_to(resolved_root) or target == resolved_root:
        raise InvalidInput(f"illegal file path: {relative!r}")
    return target


def write_files(root: Path, files: FileLayer) -> None:
    for relative, content in files.items():
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise InvalidInput(f"file too large (max {MAX_FILE_BYTES // 1024} KB): {relative}")
        path = safe_join(root, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@contextmanager
def workspace(base: Path, layers: Sequence[FileLayer]) -> Iterator[Path]:
    """A fresh `run-XXXX` directory under `base` holding every layer; always deleted afterwards."""
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    try:
        for layer in layers:
            write_files(root, layer)
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)
