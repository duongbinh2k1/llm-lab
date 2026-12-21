from collections.abc import Sequence

import numpy as np
from model import TinyDecoder, causal_mask


class KVCache:
    """Keys and values of every layer, preallocated for max_len tokens; the first `length` positions are filled."""

    def __init__(self, n_layers: int, n_heads: int, max_len: int, head_dim: int) -> None:
        self.keys = np.zeros((n_layers, n_heads, max_len, head_dim))
        self.values = np.zeros((n_layers, n_heads, max_len, head_dim))
        self.length = 0

    def __len__(self) -> int:
        return self.length

    def write(self, layer: int, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Store k, v (n_heads, n, head_dim) of `layer` at positions length .. length + n - 1, and return the keys
        and values of positions 0 .. length + n - 1 of that layer. Raise ValueError past max_len.
        Does not change `length`: call `advance` once every layer has been written.
        """
        end = self.length + k.shape[1]
        if end > self.keys.shape[2]:
            raise ValueError(f"cache full: {end} tokens > max_len = {self.keys.shape[2]}")
        self.keys[layer, :, self.length : end] = k
        self.values[layer, :, self.length : end] = v
        return self.keys[layer, :, :end], self.values[layer, :, :end]

    def advance(self, n: int) -> None:
        """The n tokens just written to every layer are now part of the cache."""
        self.length += n


def forward_with_cache(model: TinyDecoder, tokens: Sequence[int], cache: KVCache) -> np.ndarray:
    """
    Logits (n, vocab) for `tokens`, which come right after the len(cache) tokens already cached.
    Works for a prefill (many tokens, empty cache), a chunk, or one decode token. Updates the cache.
    """
    start, n = len(cache), len(tokens)
    x = model.embed(tokens, start)
    mask = causal_mask(n, start + n)
    for layer in range(model.config.n_layers):
        q, k, v = model.qkv(layer, x)
        keys, values = cache.write(layer, k, v)
        x = model.finish(layer, x, model.attend(q, keys, values, mask))
    cache.advance(n)
    return model.logits(x)


def generate(model: TinyDecoder, prompt: Sequence[int], n_new: int, use_cache: bool = True) -> list[int]:
    """Greedy decoding: prompt followed by n_new generated tokens."""
    tokens = list(prompt)
    if not use_cache:
        for _ in range(n_new):
            logits = model.forward(tokens)  # the whole sequence again, every step
            tokens.append(int(np.argmax(logits[-1])))
        return tokens
    c = model.config
    cache = KVCache(c.n_layers, c.n_heads, c.max_len, c.head_dim)
    logits = forward_with_cache(model, tokens, cache)  # prefill
    for step in range(n_new):
        tokens.append(int(np.argmax(logits[-1])))
        if step < n_new - 1:  # the last token produced is never fed back
            logits = forward_with_cache(model, tokens[-1:], cache)
    return tokens


if __name__ == "__main__":
    model = TinyDecoder()
    print("without cache:", generate(model, [5, 9], 12, use_cache=False))
    print("with cache   :", generate(model, [5, 9], 12))  # must be identical
