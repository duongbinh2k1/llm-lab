"""A Bengio-style MLP language model in PyTorch: context windows with a BOS pad, embedding lookup as a one-hot
matmul, optional tied input/output embeddings, a deterministic training loop and held-out bits per token."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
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
    if context < 1:
        raise ValueError("context must be >= 1")
    t = as_token_tensor(tokens, vocab_size)
    padded = torch.cat([torch.full((context,), vocab_size, dtype=torch.int64), t])
    x = padded.unfold(0, context, 1)[: t.numel()].clone()
    return x, t


def one_hot_lookup(ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Embedding lookup written as a matmul: one_hot(ids, weight.shape[0]) @ weight, in weight's dtype.
    Output shape ids.shape + (d,). Same values as weight[ids] and, through autograd, the same gradient.
    """
    return F.one_hot(ids, weight.shape[0]).to(weight.dtype) @ weight


def parameter_count(vocab_size: int, context: int, d_embed: int, d_hidden: int, tie_weights: bool) -> int:
    """Number of parameters of MLPLanguageModel with these sizes (see its docstring)."""
    embed = (vocab_size + 1) * d_embed
    hidden = context * d_embed * d_hidden + d_hidden
    head = vocab_size if tie_weights else d_hidden * vocab_size + vocab_size
    return embed + hidden + head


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
        if min(vocab_size, context, d_embed, d_hidden) < 1:
            raise ValueError("all sizes must be >= 1")
        if tie_weights and d_hidden != d_embed:
            raise ValueError("tied embeddings need d_hidden == d_embed")
        self.vocab_size, self.context, self.tie_weights = vocab_size, context, tie_weights
        self.embed = nn.Embedding(vocab_size + 1, d_embed)
        self.hidden = nn.Linear(context * d_embed, d_hidden)
        if tie_weights:
            self.out_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.head = nn.Linear(d_hidden, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.context:
            raise ValueError(f"expected input of shape (B, {self.context}), got {tuple(x.shape)}")
        h = torch.tanh(self.hidden(self.embed(x).flatten(1)))
        if self.tie_weights:
            return h @ self.embed.weight[: self.vocab_size].T + self.out_bias
        return self.head(h)


def train_lm(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, batch_size: int, lr: float, seed: int
) -> list[float]:
    """Deterministic training: g = torch.Generator().manual_seed(seed), optimizer torch.optim.AdamW(params, lr=lr,
    weight_decay=0.0); each step draws idx = torch.randint(0, N, (batch_size,), generator=g), then zero_grad,
    loss = F.cross_entropy(model(x[idx]), y[idx]), backward, step. Model in train mode. Returns the per-step
    losses as floats. ValueError if steps < 1, batch_size < 1, lr <= 0 or x and y disagree in length.
    """
    if steps < 1 or batch_size < 1 or lr <= 0 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
        raise ValueError("need steps >= 1, batch_size >= 1, lr > 0 and matching non-empty x, y")
    g = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, x.shape[0], (batch_size,), generator=g)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def evaluate_bits(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 4096) -> float:
    """Mean cross-entropy over every example in bits: (sum of F.cross_entropy(..., reduction="sum") over batches
    of batch_size) / N / ln 2, computed in eval mode under torch.inference_mode(); the model's previous mode is
    restored even on error. ValueError for empty or mismatched x, y or batch_size < 1.
    """
    if x.shape[0] == 0 or x.shape[0] != y.shape[0] or batch_size < 1:
        raise ValueError("need matching non-empty x, y and batch_size >= 1")
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            total = sum(
                F.cross_entropy(model(x[i : i + batch_size]), y[i : i + batch_size], reduction="sum").item()
                for i in range(0, x.shape[0], batch_size)
            )
    finally:
        model.train(was_training)
    return total / x.shape[0] / math.log(2)
