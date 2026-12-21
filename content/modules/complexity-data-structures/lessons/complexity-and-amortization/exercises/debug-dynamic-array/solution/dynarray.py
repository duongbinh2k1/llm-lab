"""A dynamic array on top of fixed-size Buffers."""

from __future__ import annotations

from typing import Any

from buffer import Buffer


class DynamicArray:
    def __init__(self) -> None:
        self._size = 0
        self._buffer = Buffer(0)

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return len(self._buffer)

    def __getitem__(self, index: int) -> Any:
        self._check(index)
        return self._buffer[index]

    def __setitem__(self, index: int, value: Any) -> None:
        self._check(index)
        self._buffer[index] = value

    def append(self, value: Any) -> None:
        if self._size == self.capacity:
            self._resize(max(1, 2 * self.capacity))
        self._buffer[self._size] = value
        self._size += 1

    def pop(self) -> Any:
        if self._size == 0:
            raise IndexError("pop from empty DynamicArray")
        self._size -= 1
        value = self._buffer[self._size]
        if self.capacity > 1 and self._size <= self.capacity // 4:
            self._resize(self.capacity // 2)
        return value

    def _resize(self, capacity: int) -> None:
        fresh = Buffer(capacity)
        for i in range(self._size):
            fresh[i] = self._buffer[i]
        self._buffer = fresh

    def _check(self, index: int) -> None:
        if not 0 <= index < self._size:
            raise IndexError(index)
