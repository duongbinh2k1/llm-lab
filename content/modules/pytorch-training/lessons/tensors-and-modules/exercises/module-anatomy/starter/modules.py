"""Anatomy of an nn.Module: registration, tied weights, buffers, parameter groups, hooks and state_dict checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping  # noqa: F401 (Callable types the hook factory)
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: F401 (F.gelu)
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
        raise NotImplementedError

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of scalar parameters, each Parameter object counted once even if it is shared (tied) between modules.
    With trainable_only, only parameters with requires_grad=True are counted. Buffers are never counted.
    """
    raise NotImplementedError


def split_decay(model: nn.Module) -> DecaySplit:
    """Names of the trainable parameters (requires_grad=True) split by dimension: ndim >= 2 (matrices, embeddings)
    decay, ndim < 2 (biases, norm gains) do not. Names and order are those of model.named_parameters(), so a tied
    parameter appears once, under its first name. Frozen parameters appear in neither tuple.
    """
    raise NotImplementedError


def decay_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    """Two optimizer parameter groups following split_decay: [{"params": [...], "weight_decay": weight_decay},
    {"params": [...], "weight_decay": 0.0}], the Parameter objects in split_decay order. ValueError if
    weight_decay < 0.
    """
    raise NotImplementedError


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
    raise NotImplementedError


def state_dict_report(model: nn.Module, state_dict: Mapping[str, torch.Tensor]) -> StateDictReport:
    """Compare a state_dict with what model.state_dict() would contain (so non-persistent buffers are not expected
    and both names of a tied weight are), without loading anything. Each tuple is sorted.
    """
    raise NotImplementedError
