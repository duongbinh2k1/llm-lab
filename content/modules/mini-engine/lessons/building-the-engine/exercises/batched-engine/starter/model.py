"""Read-only: a small Llama-style GPT that works on a flat row of tokens.

Nothing here knows which request a token belongs to. The parts that treat tokens one by one are methods of the model;
the only part that lets tokens look at each other, attention, is left to the engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 64
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 48
    rope_base: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def rotate(x: Tensor, positions: Tensor, base: float) -> Tensor:
    """RoPE on x (row, heads, head_dim), one position per row entry."""
    half = x.shape[-1] // 2
    frequency = base ** (-torch.arange(half, dtype=torch.float64) / half)
    angle = positions.to(torch.float64)[:, None, None] * frequency
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    first, second = x[..., :half], x[..., half:]
    return torch.cat([first * cos - second * sin, second * cos + first * sin], dim=-1)


class Layer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        wide, narrow = config.n_heads * config.head_dim, config.n_kv_heads * config.head_dim
        self.attn_norm = RMSNorm(config.d_model)
        self.q_proj = nn.Linear(config.d_model, wide, bias=False)
        self.k_proj = nn.Linear(config.d_model, narrow, bias=False)
        self.v_proj = nn.Linear(config.d_model, narrow, bias=False)
        self.o_proj = nn.Linear(wide, config.d_model, bias=False)
        self.mlp_norm = RMSNorm(config.d_model)
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def project(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Queries (row, n_heads, head_dim), keys and values (row, n_kv_heads, head_dim) of the row x (row, d_model).
        Queries and keys are already rotated to their positions."""
        config = self.config
        h = self.attn_norm(x)
        query = self.q_proj(h).view(-1, config.n_heads, config.head_dim)
        key = self.k_proj(h).view(-1, config.n_kv_heads, config.head_dim)
        value = self.v_proj(h).view(-1, config.n_kv_heads, config.head_dim)
        return rotate(query, positions, config.rope_base), rotate(key, positions, config.rope_base), value

    def combine(self, x: Tensor, attended: Tensor) -> Tensor:
        """The output of the layer (row, d_model), from its input x and `attended` (row, n_heads, head_dim)."""
        x = x + self.o_proj(attended.flatten(1))
        h = self.mlp_norm(x)
        out: Tensor = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return out


class TinyGPT(nn.Module):
    """embed -> layers -> norm -> lm_head. The engine drives the layers itself."""

    def __init__(self, config: ModelConfig, seed: int = 0, std: float = 0.3) -> None:
        """Random weights, large enough for the answers to depend on every token of the context."""
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(Layer(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                if parameter.ndim == 2:
                    parameter.normal_(0.0, std / math.sqrt(config.d_model / 32), generator=generator)

    def logits(self, x: Tensor) -> Tensor:
        """Logits (row, vocab_size) for the outputs x (row, d_model) of the last layer."""
        out: Tensor = self.lm_head(self.norm(x))
        return out
