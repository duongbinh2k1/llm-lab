"""Quantized KV cache of one attention layer: groups along tokens or channels, the error each of them causes in
the output, a streaming cache with closed groups and an exact window, and its size.

Keys and values have shape (heads, tokens, head_dim).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOKEN_AXIS = 1  # group along tokens: one step per channel ("per channel")
CHANNEL_AXIS = 2  # group along channels: one step per token ("per token")
SUPPORTED_BITS = (2, 4, 8)
STEP_BITS = 16  # FP16 scale
OFFSET_BITS = 16  # FP16 offset


@dataclass(frozen=True)
class Quantized:
    """x is approximately codes * scale + offset, with one scale and one offset per group."""

    codes: np.ndarray  # uint8, shape of x
    scale: np.ndarray  # shape of x, except that the grouped axis holds one entry per group
    offset: np.ndarray  # same shape as scale
    axis: int


@dataclass(frozen=True)
class CacheShape:
    """What one token of a sequence stores: a key and a value of head_dim numbers per KV head and layer."""

    layers: int
    kv_heads: int
    head_dim: int


def quantize_groups(x: np.ndarray, bits: int, group: int, axis: int) -> Quantized:
    """Codes 0..m with m = 2**bits - 1. Every `group` consecutive entries along `axis` share offset = min and
    scale = (max - min) / m (1 for a constant group); code = rint((x - offset) / scale). ValueError unless x is 3-D and
    finite, bits is supported, axis is TOKEN_AXIS or CHANNEL_AXIS and `group` divides x.shape[axis]."""
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 3 or not np.isfinite(values).all() or bits not in SUPPORTED_BITS:
        raise ValueError("need a finite 3-D array and bits in 2, 4, 8")
    if axis not in (TOKEN_AXIS, CHANNEL_AXIS) or group < 1 or values.shape[axis] % group:
        raise ValueError("axis must be 1 or 2 and group must divide it")
    shape = values.shape
    grouped = values.reshape(*shape[:axis], shape[axis] // group, group, *shape[axis + 1 :])
    levels = 2**bits - 1
    offset = grouped.min(axis=axis + 1, keepdims=True)
    scale = (grouped.max(axis=axis + 1, keepdims=True) - offset) / levels
    scale = np.where(scale > 0, scale, 1.0)
    codes = np.clip(np.rint((grouped - offset) / scale), 0, levels).astype(np.uint8)
    return Quantized(codes.reshape(shape), scale.squeeze(axis + 1), offset.squeeze(axis + 1), axis)


def dequantize(quantized: Quantized) -> np.ndarray:
    """float64 array codes * scale + offset, with the shape of the original x."""
    group = quantized.codes.shape[quantized.axis] // max(quantized.scale.shape[quantized.axis], 1)
    scale = np.repeat(quantized.scale, group, axis=quantized.axis)
    offset = np.repeat(quantized.offset, group, axis=quantized.axis)
    values: np.ndarray = quantized.codes * scale + offset
    return values


def attention(query: np.ndarray, keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One decode step: query (heads, head_dim). Returns the output (heads, head_dim) and the softmax weights
    (heads, tokens) of query . key / sqrt(head_dim); scores of any size must not overflow."""
    scores = np.einsum("hd,htd->ht", query, keys) / np.sqrt(keys.shape[-1])
    powers = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = powers / powers.sum(axis=1, keepdims=True)
    return np.einsum("ht,htd->hd", weights, values), weights


def output_errors(
    query: np.ndarray, keys: np.ndarray, values: np.ndarray, new_keys: np.ndarray, new_values: np.ndarray
) -> tuple[float, float]:
    """||change of the attention output|| / ||output|| when only the keys are replaced, then only the values."""
    exact, _ = attention(query, keys, values)
    from_keys, _ = attention(query, new_keys, values)
    from_values, _ = attention(query, keys, new_values)
    size = np.linalg.norm(exact)
    return float(np.linalg.norm(from_keys - exact) / size), float(np.linalg.norm(from_values - exact) / size)


def closed_tokens(tokens: int, group: int, exact_window: int) -> int:
    """Tokens already quantized: the largest multiple of `group` that leaves at least `exact_window` exact tokens."""
    return max(tokens - exact_window, 0) // group * group


def sequence_bytes(
    shape: CacheShape, tokens: int, bits: int, group: int, exact_window: int, float_bytes: int = 2
) -> int:
    """Bytes of one sequence, codes packed without gaps. Exact tokens cost float_bytes per number; closed tokens cost
    `bits` per number plus STEP_BITS + OFFSET_BITS for every `group` numbers, keys and values alike. A last partial byte
    counts as one."""
    numbers = 2 * shape.layers * shape.kv_heads * shape.head_dim
    closed = closed_tokens(tokens, group, exact_window)
    code_bits = closed * numbers * bits
    group_bits = closed * numbers // group * (STEP_BITS + OFFSET_BITS)
    return (tokens - closed) * numbers * float_bytes + (code_bits + group_bits + 7) // 8


def max_sequences(budget_bytes: int, shape: CacheShape, tokens: int, bits: int, group: int, exact_window: int) -> int:
    """How many sequences of `tokens` tokens (at least 1) fit in the budget."""
    return budget_bytes // sequence_bytes(shape, tokens, bits, group, exact_window)


class QuantizedKVCache:
    """Cache of one layer and one sequence. The oldest tokens live in closed groups of `group` tokens: keys grouped
    along tokens, values along channels (`group` channels share a step). The newest tokens stay exact."""

    def __init__(self, heads: int, head_dim: int, bits: int, group: int, exact_window: int) -> None:
        """ValueError unless bits is supported, group >= 1 divides head_dim and exact_window >= 0."""
        if bits not in SUPPORTED_BITS or group < 1 or head_dim % group or exact_window < 0:
            raise ValueError("bad bits, group or exact_window")
        self.shape = CacheShape(1, heads, head_dim)
        self.bits, self.group, self.exact_window = bits, group, exact_window
        self.closed: list[tuple[Quantized, Quantized]] = []  # one (keys, values) pair per closed group
        self.recent_keys = np.zeros((heads, 0, head_dim))
        self.recent_values = np.zeros((heads, 0, head_dim))

    @property
    def num_tokens(self) -> int:
        return len(self.closed) * self.group + self.recent_keys.shape[1]

    def append(self, keys: np.ndarray, values: np.ndarray) -> None:
        """Add new tokens (heads, new, head_dim), then close the oldest groups until closed_tokens(num_tokens) tokens
        are quantized. A closed group is never touched again, so the result does not depend on how the tokens were
        split into calls. ValueError, with the cache unchanged, for a wrong shape or a non-finite number."""
        expected = (self.shape.kv_heads, self.shape.head_dim)
        if keys.shape != values.shape or keys.ndim != 3 or (keys.shape[0], keys.shape[2]) != expected:
            raise ValueError("keys and values must have shape (heads, new, head_dim)")
        if not (np.isfinite(keys).all() and np.isfinite(values).all()):
            raise ValueError("keys and values must be finite")
        recent_keys = np.concatenate([self.recent_keys, keys], axis=TOKEN_AXIS)
        recent_values = np.concatenate([self.recent_values, values], axis=TOKEN_AXIS)
        ready = closed_tokens(recent_keys.shape[1], self.group, self.exact_window)
        blocks = [slice(start, start + self.group) for start in range(0, ready, self.group)]
        new_groups = [
            (
                quantize_groups(recent_keys[:, block], self.bits, self.group, TOKEN_AXIS),
                quantize_groups(recent_values[:, block], self.bits, self.group, CHANNEL_AXIS),
            )
            for block in blocks
        ]
        self.closed.extend(new_groups)
        self.recent_keys, self.recent_values = recent_keys[:, ready:], recent_values[:, ready:]

    def materialize(self) -> tuple[np.ndarray, np.ndarray]:
        """Keys and values of every token, oldest first: closed groups dequantized, recent tokens exact."""
        keys = [dequantize(pair[0]) for pair in self.closed]
        values = [dequantize(pair[1]) for pair in self.closed]
        return (
            np.concatenate([*keys, self.recent_keys], axis=TOKEN_AXIS),
            np.concatenate([*values, self.recent_values], axis=TOKEN_AXIS),
        )

    def num_bytes(self) -> int:
        """sequence_bytes of what the cache holds now, FP16 for the exact tokens."""
        return sequence_bytes(self.shape, self.num_tokens, self.bits, self.group, self.exact_window)


if __name__ == "__main__":
    llama = CacheShape(layers=32, kv_heads=8, head_dim=128)
    exact = 2 * 2 * 32 * 8 * 128 * 8192
    for bits in SUPPORTED_BITS:
        size = sequence_bytes(llama, tokens=8192, bits=bits, group=32, exact_window=128)
        print(f"{bits} bits: {size / 2**20:.1f} MiB, {exact / size:.2f} times smaller than FP16")
