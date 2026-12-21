"""An open-addressing hash map with linear probing, tombstones and rebuilding."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from typing import Any, Final

MIN_CAPACITY: Final = 8


class _Marker:
    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name


EMPTY: Final = _Marker("EMPTY")
TOMBSTONE: Final = _Marker("TOMBSTONE")


class HashMap:
    """Keys and values live in three parallel lists of slots; a slot's key is EMPTY, TOMBSTONE or a real key."""

    def __init__(self) -> None:
        self.probes = 0  # slots examined so far, across all operations
        self._reset(MIN_CAPACITY)

    def _reset(self, capacity: int) -> None:
        self._hashes: list[int] = [0] * capacity
        self._keys: list[Any] = [EMPTY] * capacity
        self._values: list[Any] = [None] * capacity
        self._size = 0
        self._tombstones = 0

    @property
    def capacity(self) -> int:
        return len(self._keys)

    def __len__(self) -> int:
        return self._size

    def _find(self, key: Hashable, key_hash: int) -> tuple[int, int]:
        """(slot holding key or -1, first reusable slot on the probe path)."""
        mask = self.capacity - 1
        index = key_hash & mask
        reusable = -1
        while True:
            self.probes += 1
            stored = self._keys[index]
            if stored is EMPTY:
                return -1, index if reusable < 0 else reusable
            if stored is TOMBSTONE:
                if reusable < 0:
                    reusable = index
            elif self._hashes[index] == key_hash and (stored is key or stored == key):
                return index, index
            index = (index + 1) & mask

    def __getitem__(self, key: Hashable) -> Any:
        found, _ = self._find(key, hash(key))
        if found < 0:
            raise KeyError(key)
        return self._values[found]

    def get(self, key: Hashable, default: Any = None) -> Any:
        found, _ = self._find(key, hash(key))
        return default if found < 0 else self._values[found]

    def __contains__(self, key: Hashable) -> bool:
        return self._find(key, hash(key))[0] >= 0

    def __setitem__(self, key: Hashable, value: Any) -> None:
        key_hash = hash(key)
        found, slot = self._find(key, key_hash)
        if found >= 0:
            self._values[found] = value
            return
        if (self._size + self._tombstones + 1) * 3 > self.capacity * 2:
            self._rebuild()
            _, slot = self._find(key, key_hash)
        if self._keys[slot] is TOMBSTONE:
            self._tombstones -= 1
        self._hashes[slot], self._keys[slot], self._values[slot] = key_hash, key, value
        self._size += 1

    def __delitem__(self, key: Hashable) -> None:
        found, _ = self._find(key, hash(key))
        if found < 0:
            raise KeyError(key)
        self._keys[found], self._values[found] = TOMBSTONE, None
        self._size -= 1
        self._tombstones += 1

    def _rebuild(self) -> None:
        """Drop tombstones; double the capacity only if the live keys alone need it."""
        capacity = self.capacity
        if (self._size + 1) * 3 > capacity:
            capacity *= 2
        old = list(self._entries())
        self._reset(capacity)
        mask = capacity - 1
        for key_hash, key, value in old:
            index = key_hash & mask
            while self._keys[index] is not EMPTY:
                index = (index + 1) & mask
            self._hashes[index], self._keys[index], self._values[index] = key_hash, key, value
        self._size = len(old)

    def _entries(self) -> Iterator[tuple[int, Any, Any]]:
        for key_hash, key, value in zip(self._hashes, self._keys, self._values, strict=True):
            if key is not EMPTY and key is not TOMBSTONE:
                yield key_hash, key, value

    def items(self) -> list[tuple[Any, Any]]:
        return [(key, value) for _, key, value in self._entries()]
