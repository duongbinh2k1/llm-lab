"""Read-only helper: a store of files in memory with the two properties of a real disk that matter here. A write can
stop half way and leave the first half of the file. A rename is atomic: it happens completely or not at all."""

from __future__ import annotations

from collections.abc import Callable


class Crash(BaseException):
    """The process died. Not an Exception: no except clause of a pipeline can handle the loss of its own process."""


Hook = Callable[[str, str], None]  # (moment, path); raises Crash to kill the process there


def _no_crash(moment: str, path: str) -> None:
    """Never dies."""


class Store:
    """Paths are plain strings such as "objects/ab12". hook is called before, in the middle of, and after every write,
    and before and after every rename: "before write", "during write", "after write", "before rename", "after rename".
    Reads do not call it. The files live in the attribute files, which survives a crash."""

    def __init__(self, files: dict[str, bytes] | None = None, hook: Hook = _no_crash) -> None:
        self.files: dict[str, bytes] = {} if files is None else files
        self.hook = hook

    def exists(self, path: str) -> bool:
        return path in self.files

    def read(self, path: str) -> bytes:
        """KeyError when there is no such file."""
        return self.files[path]

    def write(self, path: str, data: bytes) -> None:
        """Create or overwrite a file. Not atomic."""
        self.hook("before write", path)
        self.files[path] = data[: len(data) // 2]
        self.hook("during write", path)
        self.files[path] = data
        self.hook("after write", path)

    def rename(self, source: str, target: str) -> None:
        """Move a file, replacing target when it exists. Atomic. KeyError when there is no source."""
        self.hook("before rename", target)
        self.files[target] = self.files.pop(source)
        self.hook("after rename", target)
