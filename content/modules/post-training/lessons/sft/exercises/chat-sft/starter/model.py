"""Read-only: the small GPT of section 8.7 (Llama-style pre-norm blocks: RMSNorm, RoPE, GQA, SwiGLU, no biases) with two
additions: `segments`, which keeps packed sequences from seeing each other, and `hidden`, the states before the head."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    rms_eps: float = 1e-5
    rope_base: float = 10000.0

    @property
    def hd(self) -> int:
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def segment_positions(segments: torch.Tensor) -> torch.Tensor:
    """Position of every token inside its own segment: 0, 1, 2, ... restarting where the segment id changes."""
    index = torch.arange(segments.shape[1]).expand_as(segments)
    starts = torch.ones_like(segments, dtype=torch.bool)
    starts[:, 1:] = segments[:, 1:] != segments[:, :-1]
    return index - torch.where(starts, index, 0).cummax(dim=1).values


def segment_mask(segments: torch.Tensor) -> torch.Tensor:
    """(batch, 1, n, n), True where the row token may look: earlier tokens, and itself, of the same segment."""
    same = segments[:, :, None] == segments[:, None, :]
    n = segments.shape[1]
    return (same & torch.ones(n, n, dtype=torch.bool).tril())[:, None]


def rope_cos_sin(positions: torch.Tensor, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = positions[..., None].double() * inv_freq
    angles = torch.cat([angles, angles], dim=-1)[:, None]
    return angles.cos().float(), angles.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos.to(x.dtype) + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin.to(x.dtype)


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d, hd = config.d_model, config.hd
        self.attn_norm = RMSNorm(d, config.rms_eps)
        self.q_proj = nn.Linear(d, config.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(d, config.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(d, config.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(config.n_heads * hd, d, bias=False)
        self.mlp_norm = RMSNorm(d, config.rms_eps)
        self.gate_proj = nn.Linear(d, config.d_ff, bias=False)
        self.up_proj = nn.Linear(d, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        cfg = self.config
        batch, n, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(batch, n, cfg.n_heads, cfg.hd).transpose(1, 2)
        k = self.k_proj(h).view(batch, n, cfg.n_kv_heads, cfg.hd).transpose(1, 2)
        v = self.v_proj(h).view(batch, n, cfg.n_kv_heads, cfg.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        group = cfg.n_heads // cfg.n_kv_heads
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        x = x + self.o_proj(out.transpose(1, 2).reshape(batch, n, cfg.n_heads * cfg.hd))
        h = self.mlp_norm(x)
        x_out: torch.Tensor = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x_out


class GPT(nn.Module):
    """ids (batch, n) -> logits (batch, n, vocab). Causal, so right padding never changes the real tokens' outputs.

    segments (batch, n), optional: integer ids of the sequences packed in a row. A token then sees only its own segment,
    and its position counts from the start of that segment.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def hidden(self, ids: torch.Tensor, segments: torch.Tensor | None = None) -> torch.Tensor:
        """States after the final norm, (batch, n, d_model): what lm_head, or any other head, reads."""
        if segments is None:
            positions, mask = torch.arange(ids.shape[1])[None], None
        else:
            positions, mask = segment_positions(segments), segment_mask(segments)
        cos, sin = rope_cos_sin(positions, self.config.hd, self.config.rope_base)
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        out: torch.Tensor = self.norm(x)
        return out

    def forward(self, ids: torch.Tensor, segments: torch.Tensor | None = None) -> torch.Tensor:
        logits: torch.Tensor = self.lm_head(self.hidden(ids, segments))
        return logits


def init_weights(model: GPT, std: float = 0.02) -> None:
    """Section 8.7: norms = 1, o_proj and down_proj ~ N(0, std / sqrt(2 L)), every other parameter ~ N(0, std)."""
    residual_std = std / math.sqrt(2 * model.config.n_layers)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            elif name.endswith(("o_proj.weight", "down_proj.weight")):
                p.normal_(0.0, residual_std)
            else:
                p.normal_(0.0, std)


def build_model(config: ModelConfig, seed: int) -> GPT:
    """A freshly initialised model: torch.manual_seed(seed), GPT(config), init_weights."""
    torch.manual_seed(seed)
    model = GPT(config)
    init_weights(model)
    return model
