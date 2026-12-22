"""A Bengio-style MLP language model in PyTorch: context windows with a BOS pad, embedding lookup as a one-hot
matmul, optional tied input/output embeddings, a deterministic training loop and held-out bits per token."""

from __future__ import annotations

import math  # noqa: F401 (math.log(2) in evaluate_bits)

import torch
import torch.nn.functional as F  # noqa: F401 (F.one_hot, F.cross_entropy)
from torch import nn


def as_token_tensor(tokens: object, vocab_size: int) -> torch.Tensor:
    """A 1-D int64 copy of tokens with every id in [0, vocab_size); ValueError otherwise."""
    t = tokens.clone() if isinstance(tokens, torch.Tensor) else torch.as_tensor(tokens)
    if t.ndim != 1 or t.numel() == 0 or t.is_floating_point() or t.is_complex():
        raise ValueError("tokens must be a non-empty 1-D sequence of integer ids")
    t = t.to(torch.int64)
    if int(t.min()) < 0 or int(t.max()) >= vocab_size:
        raise ValueError(f"token ids must lie in [0, {vocab_size})")
    return t


def make_windows(tokens: object, vocab_size: int, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One example per position t of tokens: X[t] = the `context` tokens before t, left-padded with the BOS id
    `vocab_size` where t < context; y[t] = tokens[t]. Returns (X of shape (T, context), y of shape (T,)), both
    int64. ValueError if context < 1 or tokens is invalid.
    """
    raise NotImplementedError


def one_hot_lookup(ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Embedding lookup written as a matmul: one_hot(ids, weight.shape[0]) @ weight, in weight's dtype.
    Output shape ids.shape + (d,). Same values as weight[ids] and, through autograd, the same gradient.
    """
    raise NotImplementedError


def parameter_count(vocab_size: int, context: int, d_embed: int, d_hidden: int, tie_weights: bool) -> int:
    """Number of parameters of MLPLanguageModel with these sizes (see its docstring)."""
    raise NotImplementedError


class MLPLanguageModel(nn.Module):
    """Bengio et al. (2003) without direct connections: logits = head(tanh(hidden(concat(E[x_1], ..., E[x_c])))).

    - self.embed = nn.Embedding(vocab_size + 1, d_embed); row vocab_size is the BOS pad.
    - self.hidden = nn.Linear(context * d_embed, d_hidden).
    - untied: self.head = nn.Linear(d_hidden, vocab_size).
    - tied: requires d_hidden == d_embed; no head module, a bias self.out_bias = nn.Parameter(zeros(vocab_size)) and
      logits = h @ self.embed.weight[:vocab_size].T + self.out_bias, so input and output share one Parameter.
    forward(x): x of shape (B, context), int64 -> logits of shape (B, vocab_size).
    """

    def __init__(self, vocab_size: int, context: int, d_embed: int, d_hidden: int, tie_weights: bool = False):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def train_lm(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, batch_size: int, lr: float, seed: int
) -> list[float]:
    """Deterministic training: g = torch.Generator().manual_seed(seed), optimizer torch.optim.AdamW(params, lr=lr,
    weight_decay=0.0); each step draws idx = torch.randint(0, N, (batch_size,), generator=g), then zero_grad,
    loss = F.cross_entropy(model(x[idx]), y[idx]), backward, step. Model in train mode. Returns the per-step
    losses as floats. ValueError if steps < 1, batch_size < 1, lr <= 0 or x and y disagree in length.
    """
    raise NotImplementedError


def evaluate_bits(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 4096) -> float:
    """Mean cross-entropy over every example in bits: (sum of F.cross_entropy(..., reduction="sum") over batches
    of batch_size) / N / ln 2, computed in eval mode under torch.inference_mode(); the model's previous mode is
    restored even on error. ValueError for empty or mismatched x, y or batch_size < 1.
    """
    raise NotImplementedError
