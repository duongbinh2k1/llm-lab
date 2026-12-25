"""Read-only helper: a model runner without a model.

It keeps its own copy of every request, built only from the plans it receives, and a pool with one cell per token slot.
The "key and value" of a token is the token itself. The next token is a checksum of what is read back through the block
table, so a wrong block, a wrong position or a missed message changes the answer."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

from core import Limits, Started, StepPlan

VOCAB_SIZE = 50


def next_token(tokens: Sequence[int]) -> int:
    """The token that follows `tokens` when the request runs alone."""
    return zlib.crc32(",".join(map(str, tokens)).encode()) % VOCAB_SIZE


def answer_alone(prompt: Sequence[int], max_tokens: int, eos_id: int | None = None) -> list[int]:
    """What a request must get, whoever runs beside it."""
    tokens = list(prompt)
    while len(tokens) < len(prompt) + max_tokens:
        tokens.append(next_token(tokens))
        if tokens[-1] == eos_id:
            break
    return tokens[len(prompt) :]


@dataclass
class _Known:
    tokens: list[int]
    blocks: list[int]
    computed: int = field(default=0)


class FakeModel:
    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.known: dict[int, _Known] = {}
        self.pool: list[int | None] = [None] * (limits.total_blocks * limits.block_size)

    def execute(self, plan: StepPlan) -> dict[int, int]:
        """Run one step: request id -> next token, for every request whose last token was computed."""
        for request_id in plan.dropped:
            del self.known[request_id]  # KeyError: told to forget a request it does not know
        for item in plan.work:
            if isinstance(item, Started):
                if item.request_id in self.known:
                    raise RuntimeError(f"request {item.request_id} started twice")
                self.known[item.request_id] = _Known(list(item.tokens), list(item.blocks))
            else:
                known = self.known[item.request_id]
                known.tokens += item.new_tokens
                known.blocks += item.new_blocks
            self._write(self.known[item.request_id], item.count)
        done = {item.request_id: self.known[item.request_id] for item in plan.work}
        return {
            request_id: next_token(self._read(known))
            for request_id, known in done.items()
            if known.computed == len(known.tokens)
        }

    def _slot(self, known: _Known, position: int) -> int:
        size = self.limits.block_size
        return known.blocks[position // size] * size + position % size

    def _write(self, known: _Known, count: int) -> None:
        for position in range(known.computed, known.computed + count):
            self.pool[self._slot(known, position)] = known.tokens[position]
        known.computed += count

    def _read(self, known: _Known) -> list[int]:
        cells = [self.pool[self._slot(known, position)] for position in range(known.computed)]
        if None in cells:
            raise RuntimeError("read a slot that was never written")
        return [cell for cell in cells if cell is not None]
