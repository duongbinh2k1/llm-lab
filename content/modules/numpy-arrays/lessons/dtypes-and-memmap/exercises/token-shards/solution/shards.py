"""Token shards on disk: a fixed header followed by the token ids, read back through a memory map."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MAGIC = 0x4C4C4D4C4142  # "LLMLAB" in ASCII
VERSION = 1
HEADER_DTYPE = np.dtype("<i8")  # little-endian int64, whatever the machine
HEADER_WORDS = 32  # header = [MAGIC, VERSION, itemsize, n_tokens, vocab_size, 0, ...]: 256 bytes
HEADER_BYTES = HEADER_WORDS * HEADER_DTYPE.itemsize


def token_dtype(vocab_size: int) -> np.dtype:
    """The smallest little-endian unsigned dtype that holds every id in [0, vocab_size)."""
    if not 1 <= vocab_size <= 2**32:
        raise ValueError(f"vocab_size must be in [1, 2**32], got {vocab_size}")
    return np.dtype("<u2") if vocab_size <= 2**16 else np.dtype("<u4")


def write_shard(path: str | Path, tokens: np.ndarray, vocab_size: int) -> None:
    """Write tokens to path as one shard, atomically: a reader sees the old file or the new one, never half."""
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f"tokens must be a 1-D integer array, got shape {tokens.shape} and dtype {tokens.dtype}")
    dtype = token_dtype(vocab_size)
    if tokens.size and (tokens.min() < 0 or tokens.max() >= vocab_size):
        raise ValueError(f"token ids must be in [0, {vocab_size})")
    header = np.zeros(HEADER_WORDS, dtype=HEADER_DTYPE)
    header[:5] = (MAGIC, VERSION, dtype.itemsize, tokens.size, vocab_size)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(header.tobytes())
            tokens.astype(dtype, copy=False).tofile(f)
        os.replace(tmp, path)  # atomic rename on the same filesystem
    finally:
        tmp.unlink(missing_ok=True)


def open_shard(path: str | Path) -> np.memmap:
    """Read-only memory map of a shard's tokens; nothing is read from disk until it is indexed."""
    size = os.path.getsize(path)
    if size < HEADER_BYTES:
        raise ValueError(f"{path}: {size} bytes is shorter than the {HEADER_BYTES}-byte header")
    header = np.fromfile(path, dtype=HEADER_DTYPE, count=HEADER_WORDS)
    magic, version, itemsize, n_tokens = (int(v) for v in header[:4])
    if magic != MAGIC:
        raise ValueError(f"{path}: not a token shard (magic {magic:#x})")
    if version != VERSION:
        raise ValueError(f"{path}: unsupported shard version {version}")
    if itemsize not in (2, 4):
        raise ValueError(f"{path}: unsupported token size {itemsize}")
    if size != HEADER_BYTES + n_tokens * itemsize:
        raise ValueError(f"{path}: header promises {n_tokens} tokens but the file has {size} bytes")
    dtype = np.dtype(f"<u{itemsize}")
    return np.memmap(path, dtype=dtype, mode="r", offset=HEADER_BYTES, shape=(n_tokens,))


def get_batch(
    tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """batch_size random windows of block_size + 1 tokens: inputs x and next-token targets y, both int64."""
    if batch_size < 1 or block_size < 1:
        raise ValueError("batch_size and block_size must be positive")
    if tokens.shape[0] <= block_size:
        raise ValueError(f"need more than {block_size} tokens, the shard has {tokens.shape[0]}")
    starts = rng.integers(0, tokens.shape[0] - block_size, size=batch_size)  # last start leaves room for y
    windows = tokens[starts[:, None] + np.arange(block_size + 1)].astype(np.int64)  # reads only these pages
    return windows[:, :-1], windows[:, 1:]
