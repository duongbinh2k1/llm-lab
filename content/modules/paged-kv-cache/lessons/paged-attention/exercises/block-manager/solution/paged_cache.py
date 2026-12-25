"""A paged KV cache: a manager that hands out fixed-size blocks, and attention that reads them through a block table.

The manager only does bookkeeping (ids and counts). The arrays, called pools, belong to the caller. A pool holds the
keys or the values of one layer and has shape (num_blocks, block_size, heads, head_dim). One block table serves every
layer.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class OutOfBlocks(Exception):
    """The pool cannot hold the tokens. Nothing has changed: the caller decides who waits and who gives blocks back."""


@dataclass(frozen=True)
class BlockCopy:
    """Copy the whole block source into the block target, in every pool, before writing the new tokens."""

    source: int
    target: int


@dataclass(frozen=True)
class PartialAttention:
    """Attention of every query over a part of the positions, in a form that can still be merged with other parts."""

    top: Array  # (heads, queries): largest score seen, -inf when the query may see no position of this part
    weight: Array  # (heads, queries): sum of exp(score - top), 0 when nothing is visible
    value: Array  # (heads, queries, head_dim): sum of exp(score - top) * value, 0 when nothing is visible


# ---------------------------------------------------------------- bookkeeping
class BlockManager:
    """Which blocks each sequence uses. Sequences that share a prefix may share blocks, counted by reference."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        """Provided. ValueError unless both are at least 1."""
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be at least 1")
        self.block_size = block_size
        self._free: deque[int] = deque(range(num_blocks))
        self._ref_counts = [0] * num_blocks
        self._tables: dict[str, list[int]] = {}
        self._lengths: dict[str, int] = {}

    @property
    def num_free_blocks(self) -> int:
        """Provided."""
        return len(self._free)

    def num_tokens(self, sequence: str) -> int:
        """Provided. KeyError for an unknown sequence."""
        return self._lengths[sequence]

    def block_table(self, sequence: str) -> tuple[int, ...]:
        """Provided. Physical block of each logical block, in order. KeyError for an unknown sequence."""
        return tuple(self._tables[sequence])

    def ref_count(self, block: int) -> int:
        """Provided. Number of block tables that contain the block."""
        return self._ref_counts[block]

    def blocks_needed(self, sequence: str, new_tokens: int) -> int:
        """How many free blocks append(sequence, new_tokens) would take, the copy of a shared last block included. An
        unknown sequence counts as an empty one. Changes nothing. ValueError when new_tokens < 0."""
        if new_tokens < 0:
            raise ValueError("new_tokens must not be negative")
        length = self._lengths.get(sequence, 0)
        table = self._tables.get(sequence, [])
        growth = -(-(length + new_tokens) // self.block_size) - len(table)
        return growth + int(new_tokens > 0 and self._must_copy_last(sequence))

    def append(self, sequence: str, new_tokens: int) -> list[BlockCopy]:
        """Make room for new_tokens at the end of the sequence; an unknown sequence is created. Returns the copies the
        caller must carry out before it writes and before any other call that changes this manager: one when the last
        block is partly filled and shared (the table of this sequence already points to a new block, the others keep the
        old one, whose count went down), otherwise none. All or nothing: OutOfBlocks when blocks_needed exceeds
        num_free_blocks, ValueError when new_tokens < 0, and in both cases nothing changes."""
        if self.blocks_needed(sequence, new_tokens) > self.num_free_blocks:
            raise OutOfBlocks(sequence)
        must_copy = new_tokens > 0 and self._must_copy_last(sequence)
        table = self._tables.setdefault(sequence, [])
        length = self._lengths.get(sequence, 0) + new_tokens
        copies = []
        if must_copy:
            source = table[-1]
            table[-1] = self._take()
            self._release(source)
            copies.append(BlockCopy(source, table[-1]))
        while len(table) * self.block_size < length:
            table.append(self._take())
        self._lengths[sequence] = length
        return copies

    def fork(self, parent: str, child: str) -> None:
        """Start child with the same tokens as parent, sharing every block. No block is taken. KeyError for an unknown
        parent, ValueError when child already exists."""
        table = self._tables[parent]
        if child in self._tables:
            raise ValueError(f"{child} already exists")
        self._tables[child] = list(table)
        self._lengths[child] = self._lengths[parent]
        for block in table:
            self._ref_counts[block] += 1

    def truncate(self, sequence: str, num_tokens: int) -> None:
        """Keep only the first num_tokens tokens and give back the blocks that hold none of them. The sequence stays
        known, even with 0 tokens. KeyError for an unknown sequence, ValueError unless 0 <= num_tokens <= its length."""
        if not 0 <= num_tokens <= self._lengths[sequence]:
            raise ValueError("num_tokens must be between 0 and the current length")
        table = self._tables[sequence]
        while table and (len(table) - 1) * self.block_size >= num_tokens:
            self._release(table.pop())
        self._lengths[sequence] = num_tokens

    def free(self, sequence: str) -> None:
        """Forget the sequence and give back its blocks. A block becomes free when no table contains it any more.
        KeyError for an unknown sequence."""
        for block in self._tables.pop(sequence):
            self._release(block)
        del self._lengths[sequence]

    def _must_copy_last(self, sequence: str) -> bool:
        """Whether writing one more token would touch a block that another sequence also reads."""
        if self._lengths.get(sequence, 0) % self.block_size == 0:
            return False
        return self._ref_counts[self._tables[sequence][-1]] > 1

    def _take(self) -> int:
        """Provided. A free block, now with one reference. Which one is not part of the contract."""
        block = self._free.popleft()
        self._ref_counts[block] = 1
        return block

    def _release(self, block: int) -> None:
        """Provided. Drop one reference; at zero the block is free."""
        self._ref_counts[block] -= 1
        if self._ref_counts[block] == 0:
            self._free.append(block)


# ---------------------------------------------------------------- the arrays
def apply_copies(pool: Array, copies: Sequence[BlockCopy]) -> None:
    """Provided. Carry out the copies in one pool, in place."""
    for copy in copies:
        pool[copy.target] = pool[copy.source]


def write_kv(pool: Array, table: Sequence[int], start: int, values: Array) -> None:
    """Write values, shape (n, heads, head_dim), into the slots of positions start .. start + n - 1, in place. Position
    i lives in block table[i // block_size], slot i % block_size. ValueError, with nothing written, when start < 0 or
    when the table does not reach the last position."""
    block_size = pool.shape[1]
    if start < 0 or start + len(values) > len(table) * block_size:
        raise ValueError("the block table does not cover these positions")
    positions = np.arange(start, start + len(values))
    blocks = np.asarray(table, dtype=np.intp)[positions // block_size]
    pool[blocks, positions % block_size] = values


def attend_block(query: Array, keys: Array, values: Array, visible: NDArray[np.bool_]) -> PartialAttention:
    """Attention over the positions of one block. query has shape (heads, queries, head_dim), keys and values
    (positions, heads, head_dim), visible (queries, positions). The score is q . k / sqrt(head_dim). Scores in the
    thousands must not overflow."""
    scores = np.einsum("hqd,phd->hqp", query, keys) / math.sqrt(query.shape[-1])
    scores = np.where(visible, scores, -np.inf)
    top = scores.max(axis=-1)
    reference = np.where(np.isneginf(top), 0.0, top)
    weights = np.exp(scores - reference[..., None])
    return PartialAttention(top, weights.sum(axis=-1), np.einsum("hqp,phd->hqd", weights, values))


def merge_partials(first: PartialAttention, second: PartialAttention) -> PartialAttention:
    """The partial attention over the positions of both parts. The parts have different tops, so each is rescaled to the
    larger one before adding. A query that sees nothing in either part keeps top = -inf and zeros, never NaN."""
    top = np.maximum(first.top, second.top)
    reference = np.where(np.isneginf(top), 0.0, top)
    scale_first = np.exp(first.top - reference)
    scale_second = np.exp(second.top - reference)
    return PartialAttention(
        top,
        scale_first * first.weight + scale_second * second.weight,
        scale_first[..., None] * first.value + scale_second[..., None] * second.value,
    )


def paged_attention(query: Array, key_pool: Array, value_pool: Array, table: Sequence[int], num_tokens: int) -> Array:
    """Causal attention of the last tokens of a sequence over its paged cache, shape (heads, queries, head_dim).

    query holds the last query.shape[1] of the num_tokens positions; each sees itself and everything before it. Reads
    one block at a time. The result never depends on a slot at position num_tokens or beyond, which holds garbage.
    ValueError unless 1 <= queries <= num_tokens and the table covers num_tokens positions."""
    block_size, queries = key_pool.shape[1], query.shape[1]
    if not 1 <= queries <= num_tokens or num_tokens > len(table) * block_size:
        raise ValueError("the queries must be the last of num_tokens positions covered by the table")
    query_positions = np.arange(num_tokens - queries, num_tokens)
    result: PartialAttention | None = None
    for start in range(0, num_tokens, block_size):
        used = min(block_size, num_tokens - start)
        block = table[start // block_size]
        visible = np.arange(start, start + used) <= query_positions[:, None]
        part = attend_block(query, key_pool[block, :used], value_pool[block, :used], visible)
        result = part if result is None else merge_partials(result, part)
    assert result is not None  # num_tokens >= 1
    output: Array = result.value / result.weight[..., None]
    return output


def main() -> None:
    """Two answers sampled from one prompt of 6 tokens, blocks of 4."""
    manager = BlockManager(num_blocks=6, block_size=4)
    manager.append("a", 6)
    manager.fork("a", "b")
    print("fork      a", manager.block_table("a"), "b", manager.block_table("b"), "free", manager.num_free_blocks)
    print("append b ", manager.append("b", 1))
    print("append a ", manager.append("a", 1))
    print("after     a", manager.block_table("a"), "b", manager.block_table("b"), "free", manager.num_free_blocks)
    manager.free("a")
    print("free a    b", manager.block_table("b"), "free", manager.num_free_blocks)


if __name__ == "__main__":
    main()
