"""Anatomy of an nn.Module: registration, tied weights, buffers, parameter groups, hooks and state_dict checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class DecaySplit:
    decay: tuple[str, ...]  # names of trainable parameters with ndim >= 2, in named_parameters() order
    no_decay: tuple[str, ...]  # names of trainable parameters with ndim < 2, in named_parameters() order


@dataclass(frozen=True)
class ActivationStats:
    mean: float
    std: float  # population standard deviation (correction=0)
    absmax: float


@dataclass(frozen=True)
class StateDictReport:
    missing: tuple[str, ...]  # keys the model expects but the state_dict lacks, sorted
    unexpected: tuple[str, ...]  # keys in the state_dict the model does not have, sorted
    shape_mismatch: tuple[str, ...]  # keys present in both with different shapes, sorted


class TinyLM(nn.Module):
    """A tiny next-token model with a tied output head.

    Submodules, created in this order: embed = nn.Embedding(vocab_size, d_model), pos = nn.Embedding(max_len,
    d_model), norm = nn.LayerNorm(d_model), fc1 = nn.Linear(d_model, d_hidden), fc2 = nn.Linear(d_hidden, d_model),
    lm_head = nn.Linear(d_model, vocab_size, bias=False) whose weight IS embed.weight (same Parameter object).
    Non-persistent buffer "positions" = torch.arange(max_len). forward(ids) with ids of shape (B, T), T <= max_len:
    x = embed(ids) + pos(positions[:T]); h = x + fc2(gelu(fc1(norm(x)))); return lm_head(h), shape (B, T, vocab_size).
    ValueError if T > max_len, or at construction if a size is < 1.
    """

    def __init__(self, vocab_size: int, d_model: int, d_hidden: int, max_len: int) -> None:
        super().__init__()
        if min(vocab_size, d_model, d_hidden, max_len) < 1:
            raise ValueError("all sizes must be >= 1")
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.register_buffer("positions", torch.arange(max_len), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        seq_len = ids.shape[-1]
        if seq_len > self.positions.numel():
            raise ValueError(f"sequence length {seq_len} exceeds max_len {self.positions.numel()}")
        x = self.embed(ids) + self.pos(self.positions[:seq_len])
        h = x + self.fc2(F.gelu(self.fc1(self.norm(x))))
        return self.lm_head(h)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of scalar parameters, each Parameter object counted once even if it is shared (tied) between modules.
    With trainable_only, only parameters with requires_grad=True are counted. Buffers are never counted.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def split_decay(model: nn.Module) -> DecaySplit:
    """Names of the trainable parameters (requires_grad=True) split by dimension: ndim >= 2 (matrices, embeddings)
    decay, ndim < 2 (biases, norm gains) do not. Names and order are those of model.named_parameters(), so a tied
    parameter appears once, under its first name. Frozen parameters appear in neither tuple.
    """
    decay: list[str] = []
    no_decay: list[str] = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (decay if param.ndim >= 2 else no_decay).append(name)
    return DecaySplit(tuple(decay), tuple(no_decay))


def decay_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    """Two optimizer parameter groups following split_decay: [{"params": [...], "weight_decay": weight_decay},
    {"params": [...], "weight_decay": 0.0}], the Parameter objects in split_decay order. ValueError if
    weight_decay < 0.
    """
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    split = split_decay(model)
    params = dict(model.named_parameters())
    return [
        {"params": [params[name] for name in split.decay], "weight_decay": float(weight_decay)},
        {"params": [params[name] for name in split.no_decay], "weight_decay": 0.0},
    ]


def _stats(output: torch.Tensor) -> ActivationStats:
    values = output.detach().to(torch.float64)
    return ActivationStats(
        mean=float(values.mean()), std=float(values.std(correction=0)), absmax=float(values.abs().max())
    )


def activation_stats(
    model: nn.Module, inputs: torch.Tensor, module_types: tuple[type[nn.Module], ...] = (nn.Linear,)
) -> dict[str, ActivationStats]:
    """Run model(inputs) once under torch.no_grad() with a forward hook on every submodule (named_modules(), the
    root included) that is an instance of one of module_types, and return {module name: stats of its output tensor},
    computed in float64. A module called several times keeps the stats of its last call; a module never called is
    absent. All hooks are removed before returning, also when the forward raises. The training flag is not changed.
    """
    stats: dict[str, ActivationStats] = {}
    handles = []

    def make_hook(name: str) -> Callable[[nn.Module, object, torch.Tensor], None]:
        def hook(module: nn.Module, args: object, output: torch.Tensor) -> None:
            stats[name] = _stats(output)

        return hook

    try:
        for name, module in model.named_modules():
            if isinstance(module, module_types):
                handles.append(module.register_forward_hook(make_hook(name)))
        with torch.no_grad():
            model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    return stats


def state_dict_report(model: nn.Module, state_dict: Mapping[str, torch.Tensor]) -> StateDictReport:
    """Compare a state_dict with what model.state_dict() would contain (so non-persistent buffers are not expected
    and both names of a tied weight are), without loading anything. Each tuple is sorted.
    """
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    mismatch = sorted(
        k for k in set(expected) & set(state_dict) if tuple(expected[k].shape) != tuple(state_dict[k].shape)
    )
    return StateDictReport(tuple(missing), tuple(unexpected), tuple(mismatch))
