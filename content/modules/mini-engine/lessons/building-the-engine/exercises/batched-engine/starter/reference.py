"""Read-only: the specification of the engine. One request, no cache, no batch, plain loops.

Every token is a forward pass over the whole sequence so far. Slow, but there is little in it to get wrong."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from model import Layer, TinyGPT

Tensor = torch.Tensor


def causal_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Attention of a whole sequence, one token and one head at a time."""
    n, n_heads, head_dim = query.shape
    group = n_heads // key.shape[1]
    out = torch.zeros_like(query)
    for i in range(n):
        for h in range(n_heads):
            scores = key[: i + 1, h // group] @ query[i, h] / math.sqrt(head_dim)
            out[i, h] = scores.softmax(0) @ value[: i + 1, h // group]
    return out


@torch.inference_mode()
def next_logits(model: TinyGPT, tokens: Sequence[int]) -> Tensor:
    """Logits (vocab_size,) after the last token, everything computed from the start."""
    x: Tensor = model.embed(torch.tensor(tokens))
    positions = torch.arange(len(tokens))
    for layer in model.layers:
        assert isinstance(layer, Layer)
        x = layer.combine(x, causal_attention(*layer.project(x, positions)))
    return model.logits(x[-1:])[0]


def greedy_alone(model: TinyGPT, prompt: Sequence[int], max_tokens: int) -> list[int]:
    """The greedy answer to one prompt."""
    tokens = list(prompt)
    for _ in range(max_tokens):
        tokens.append(int(next_logits(model, tokens).argmax()))
    return tokens[len(prompt) :]
