"""Read-only helper for the exercise: a tiny attention language model with a preallocated, truncatable KV cache.

The weights are random, so the text it writes means nothing; what matters is that every logit depends on every cached
token and on its position. A cache that keeps a rejected token, or skips one, changes the output."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

MIN_TEMPERATURE = 1e-6  # at or below this, token_distribution is greedy


class KVCache:
    """Keys and values of the first `length` tokens; the slots after them are free."""

    def __init__(self, max_len: int, d_model: int) -> None:
        self.keys = np.zeros((max_len, d_model))
        self.values = np.zeros((max_len, d_model))
        self.length = 0

    def truncate(self, length: int) -> None:
        """Forget every token after the first `length`. ValueError when the cache is shorter than that."""
        if not 0 <= length <= self.length:
            raise ValueError(f"cannot truncate a cache of {self.length} tokens to {length}")
        self.length = length


class TinyLM:
    """One attention layer with position vectors. `blend_with` moves the weights towards another model (0 = unrelated,
    1 = identical), which gives a draft model that agrees with its target more or less often."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int,
        seed: int,
        blend_with: TinyLM | None = None,
        blend: float = 0.0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model
        scale = d_model**-0.5
        shapes = {
            "embed": ((vocab_size, d_model), 1.0),
            "position": ((max_len, d_model), 1.0),
            "query": ((d_model, d_model), scale),
            "key": ((d_model, d_model), scale),
            "value": ((d_model, d_model), scale),
            "output": ((d_model, vocab_size), 1.5 * scale),
        }
        self.weights = {name: rng.normal(size=shape) * std for name, (shape, std) in shapes.items()}
        if blend_with is not None:
            self.weights = {
                name: (1 - blend) * own + blend * blend_with.weights[name] for name, own in self.weights.items()
            }

    def new_cache(self) -> KVCache:
        return KVCache(self.max_len, self.d_model)

    def forward(self, tokens: Sequence[int], cache: KVCache) -> np.ndarray:
        """Logits (len(tokens), vocab_size): row i predicts the token after tokens[i]. The tokens follow the cached ones
        and are added to the cache. ValueError on no token, or when they do not fit in max_len."""
        start, end = cache.length, cache.length + len(tokens)
        if len(tokens) == 0:
            raise ValueError("forward needs at least one token")
        if end > self.max_len:
            raise ValueError(f"{end} tokens do not fit in max_len {self.max_len}")
        w = self.weights
        x = w["embed"][np.asarray(tokens)] + w["position"][start:end]
        cache.keys[start:end] = x @ w["key"]
        cache.values[start:end] = x @ w["value"]
        cache.length = end
        scores = x @ w["query"] @ cache.keys[:end].T / np.sqrt(self.d_model)
        future = np.arange(end)[None, :] > np.arange(start, end)[:, None]
        scores = np.where(future, -np.inf, scores)
        attention = np.exp(scores - scores.max(axis=1, keepdims=True))
        attention /= attention.sum(axis=1, keepdims=True)
        return np.asarray((x + attention @ cache.values[:end]) @ w["output"])


def token_distribution(logits: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(logits / temperature) over the last axis; at temperature 0, all the mass on the largest logit (the lowest
    id on a tie)."""
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature <= MIN_TEMPERATURE:
        return np.eye(logits.shape[-1])[logits.argmax(axis=-1)]
    z = logits / temperature
    weights = np.exp(z - z.max(axis=-1, keepdims=True))
    return np.asarray(weights / weights.sum(axis=-1, keepdims=True))


def draw(probs: np.ndarray, rng: np.random.Generator) -> int:
    """One token id from a 1-D distribution. A token of probability 0 is never drawn."""
    cdf = np.cumsum(probs)
    index = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
    return min(index, int(np.flatnonzero(probs)[-1]))


def generate_plain(
    model: TinyLM, prompt: Sequence[int], max_new_tokens: int, temperature: float, rng: np.random.Generator
) -> list[int]:
    """The reference: one forward per token."""
    cache = model.new_cache()
    logits = model.forward(prompt, cache)
    tokens = [draw(token_distribution(logits[-1], temperature), rng)]
    while len(tokens) < max_new_tokens:
        logits = model.forward(tokens[-1:], cache)
        tokens.append(draw(token_distribution(logits[-1], temperature), rng))
    return tokens
