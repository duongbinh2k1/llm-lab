"""Token shards on disk: a fixed header followed by the token ids, read back through a memory map."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MAGIC = 0x4C4C4D4C4142  # "LLMLAB" in ASCII
VERSION = 1
HEADER_DTYPE = np.dtype("<i8")  # little-endian int64, whatever the machine
HEADER_WORDS = 32  # header = [MAGIC, VERSION, itemsize, n_tokens, vocab_size, 0, ...]: 256 bytes
HEADER_BYTES = HEADER_WORDS * HEADER_DTYPE.itemsize


def token_dtype(vocab_size: int) -> np.dtype:
    """The smallest little-endian unsigned dtype that holds every id in [0, vocab_size)."""
    raise NotImplementedError


def write_shard(path: str | Path, tokens: np.ndarray, vocab_size: int) -> None:
    """Write tokens to path as one shard, atomically: a reader sees the old file or the new one, never half."""
    raise NotImplementedError


def open_shard(path: str | Path) -> np.memmap:
    """Read-only memory map of a shard's tokens; nothing is read from disk until it is indexed."""
    raise NotImplementedError


def get_batch(
    tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """batch_size random windows of block_size + 1 tokens: inputs x and next-token targets y, both int64."""
    raise NotImplementedError
