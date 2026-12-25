"""A deterministic network of p ranks that counts what crosses it. Provided: do not edit.

Ranks are positions 0..p-1 of a Python list, and the only way data may move between them is `Fabric.exchange`.
One call is one round: every rank sends at most one message and receives at most one, all at the same time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy.typing as npt

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class Message:
    """`payload` travels from rank `src` to rank `dst`."""

    src: int
    dst: int
    payload: Array


class Fabric:
    """The links between `p` ranks; consecutive blocks of `ranks_per_node` ranks form a node (default: one node)."""

    def __init__(self, p: int, ranks_per_node: int | None = None) -> None:
        per_node = p if ranks_per_node is None else ranks_per_node
        if p < 1 or per_node < 1 or p % per_node != 0:
            raise ValueError(f"need p >= 1 and nodes of equal size, got p={p}, ranks_per_node={ranks_per_node}")
        self.p = p
        self.ranks_per_node = per_node
        self.messages_sent = [0] * p
        self.bytes_sent = [0] * p
        self.inter_node_bytes = 0
        self._largest_message: list[int] = []

    @property
    def rounds(self) -> int:
        """Number of rounds so far."""
        return len(self._largest_message)

    def exchange(self, messages: Iterable[Message]) -> dict[int, Array]:
        """Deliver one round of messages and return {dst: a copy of the payload}. No message, no round."""
        batch = list(messages)
        self._check(batch)
        for message in batch:
            size = message.payload.nbytes
            self.messages_sent[message.src] += 1
            self.bytes_sent[message.src] += size
            if message.src // self.ranks_per_node != message.dst // self.ranks_per_node:
                self.inter_node_bytes += size
        if batch:
            self._largest_message.append(max(message.payload.nbytes for message in batch))
        return {message.dst: message.payload.copy() for message in batch}

    def time_s(self, alpha_s: float, link_bytes_per_s: float) -> float:
        """Modelled time so far: each round costs alpha plus its largest message over the link bandwidth."""
        return sum(alpha_s + size / link_bytes_per_s for size in self._largest_message)

    def _check(self, batch: list[Message]) -> None:
        for message in batch:
            if not (0 <= message.src < self.p and 0 <= message.dst < self.p):
                raise ValueError(f"rank outside 0..{self.p - 1}: {message.src} -> {message.dst}")
            if message.src == message.dst:
                raise ValueError(f"rank {message.src} sends to itself: local data does not use the network")
        if len({m.src for m in batch}) < len(batch) or len({m.dst for m in batch}) < len(batch):
            raise ValueError("in one round a rank may send one message and receive one message")
