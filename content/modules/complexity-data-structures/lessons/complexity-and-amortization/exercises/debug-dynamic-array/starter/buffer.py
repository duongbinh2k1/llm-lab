"""A fixed-size block of memory that counts every write. Read-only for this exercise."""

from __future__ import annotations

from typing import Any


class Buffer:
    writes = 0  # total writes into any Buffer, across all instances

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self._slots: list[Any] = [None] * capacity

    def __len__(self) -> int:
        return len(self._slots)

    def __getitem__(self, index: int) -> Any:
        if not 0 <= index < len(self._slots):
            raise IndexError(index)
        return self._slots[index]

    def __setitem__(self, index: int, value: Any) -> None:
        if not 0 <= index < len(self._slots):
            raise IndexError(index)
        Buffer.writes += 1
        self._slots[index] = value
