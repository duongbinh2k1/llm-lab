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

    def __getitem__(self, key: Hashable) -> Any:
        """The value for key; KeyError if absent."""
        raise NotImplementedError

    def get(self, key: Hashable, default: Any = None) -> Any:
        raise NotImplementedError

    def __contains__(self, key: Hashable) -> bool:
        raise NotImplementedError

    def __setitem__(self, key: Hashable, value: Any) -> None:
        """Insert or overwrite. Rebuild first if a new key would push (size + tombstones) above 2/3."""
        raise NotImplementedError

    def __delitem__(self, key: Hashable) -> None:
        """Replace the key by a TOMBSTONE; KeyError if absent."""
        raise NotImplementedError

    def _entries(self) -> Iterator[tuple[int, Any, Any]]:
        for key_hash, key, value in zip(self._hashes, self._keys, self._values, strict=True):
            if key is not EMPTY and key is not TOMBSTONE:
                yield key_hash, key, value

    def items(self) -> list[tuple[Any, Any]]:
        return [(key, value) for _, key, value in self._entries()]
