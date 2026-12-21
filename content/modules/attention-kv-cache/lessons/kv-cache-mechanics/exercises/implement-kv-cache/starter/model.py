"""
A tiny decoder-only Transformer in NumPy, used by the KV cache exercise. Given: do not edit.

Pre-norm blocks (x + attention(norm(x)), then x + mlp(norm(x))), learned position embeddings, causal multi-head
attention and a ReLU MLP. The building blocks are public so that a decoder with a KV cache can be assembled
from them; `forward` is the reference: the whole sequence, no cache.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    vocab: int = 64
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    max_len: int = 64

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def causal_mask(n_q: int, n_k: int) -> np.ndarray:
    """(n_q, n_k) bool, True where the query may look; the queries are the last n_q of the n_k positions."""
    return np.tril(np.ones((n_q, n_k), dtype=bool), k=n_k - n_q)


def _norm(x: np.ndarray) -> np.ndarray:
    """RMSNorm without a learned scale."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


class TinyDecoder:
    def __init__(self, config: Config = Config(), seed: int = 0) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        d, f = config.d_model, 4 * config.d_model
        self.tok_emb = rng.standard_normal((config.vocab, d))
        self.pos_emb = rng.standard_normal((config.max_len, d)) * 0.5
        self.w_out = rng.standard_normal((d, config.vocab)) / np.sqrt(d)
        self.layers = [
            {
                "w_q": rng.standard_normal((d, d)) / np.sqrt(d),
                "w_k": rng.standard_normal((d, d)) / np.sqrt(d),
                "w_v": rng.standard_normal((d, d)) / np.sqrt(d),
                "w_o": rng.standard_normal((d, d)) / np.sqrt(d),
                "w_1": rng.standard_normal((d, f)) / np.sqrt(d),
                "w_2": rng.standard_normal((f, d)) / np.sqrt(f),
            }
            for _ in range(config.n_layers)
        ]

    def embed(self, tokens: Sequence[int], start: int) -> np.ndarray:
        """(n, d_model): token embeddings plus the embeddings of positions start .. start + n - 1."""
        n = len(tokens)
        if start < 0 or start + n > self.config.max_len:
            raise ValueError(f"positions {start}..{start + n - 1} exceed max_len = {self.config.max_len}")
        return self.tok_emb[np.asarray(tokens, dtype=int)] + self.pos_emb[start : start + n]

    def qkv(self, layer: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Queries, keys and values of the tokens in x (n, d_model), each (n_heads, n, head_dim)."""
        w = self.layers[layer]
        h = _norm(x)
        return tuple(self._split(h @ w[name]) for name in ("w_q", "w_k", "w_v"))  # type: ignore[return-value]

    @staticmethod
    def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Scaled dot-product attention per head: q (H, n_q, d), k and v (H, n_k, d) -> (H, n_q, d)."""
        scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        e = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return (e / e.sum(axis=-1, keepdims=True)) @ v

    def finish(self, layer: int, x: np.ndarray, heads: np.ndarray) -> np.ndarray:
        """The rest of the block: x + merged heads @ w_o, then + MLP. x (n, d_model), heads (H, n, head_dim)."""
        w = self.layers[layer]
        x = x + self._merge(heads) @ w["w_o"]
        return x + np.maximum(_norm(x) @ w["w_1"], 0.0) @ w["w_2"]

    def logits(self, x: np.ndarray) -> np.ndarray:
        """(n, vocab) next-token logits from the last layer's output x (n, d_model)."""
        return _norm(x) @ self.w_out

    def forward(self, tokens: Sequence[int]) -> np.ndarray:
        """Reference: logits (n, vocab) for every position of the whole sequence, recomputing everything."""
        x = self.embed(tokens, 0)
        n = len(tokens)
        for layer in range(self.config.n_layers):
            q, k, v = self.qkv(layer, x)
            x = self.finish(layer, x, self.attend(q, k, v, causal_mask(n, n)))
        return self.logits(x)

    def _split(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        return x.reshape(n, self.config.n_heads, self.config.head_dim).swapaxes(0, 1)

    @staticmethod
    def _merge(x: np.ndarray) -> np.ndarray:
        h, n, d = x.shape
        return x.swapaxes(0, 1).reshape(n, h * d)
