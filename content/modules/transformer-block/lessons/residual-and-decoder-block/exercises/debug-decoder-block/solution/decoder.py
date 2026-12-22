"""A Llama-style decoder: pre-norm blocks with GQA attention and a SwiGLU MLP, a final norm, a KV cache, the
GPT-2 residual initialisation, and the parameter and FLOP counts of a model computed from its config."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

KVCache = tuple[torch.Tensor, torch.Tensor]  # keys and values of one layer, each (batch, kv_heads, n, head_dim)
RESIDUAL_OUTPUTS = ("o_proj", "down_proj")  # the two projections that write into the residual stream


@dataclass(frozen=True)
class DecoderConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    head_dim: int | None = None  # default d_model // n_heads
    rms_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.d_ff)
        if min(sizes) < 1 or (self.head_dim is not None and self.head_dim < 1):
            raise ValueError("all sizes must be >= 1")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.hd % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def hd(self) -> int:
        return self.head_dim if self.head_dim is not None else self.d_model // self.n_heads


class RMSNorm(nn.Module):
    """Hugging Face LlamaRMSNorm: normalise in float32, cast back, then multiply by the weight."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.to(torch.promote_types(x.dtype, torch.float32))
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin tables of shape (len(positions), head_dim) in the split-halves layout, angles in float64."""
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x of shape (batch, heads, n, head_dim) by position (section 8.1, lesson 2); a black box here."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos.to(x.dtype) + rotated * sin.to(x.dtype)).to(x.dtype)


def causal_mask(n_q: int, n_k: int) -> torch.Tensor:
    """Boolean (n_q, n_k) mask, True where attention is allowed. The n_q queries are the LAST n_q of the n_k
    positions, so query i may see key j iff j <= i + (n_k - n_q).
    """
    return torch.ones(n_q, n_k, dtype=torch.bool).tril(diagonal=n_k - n_q)


class Attention(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        hd = config.hd
        self.q_proj = nn.Linear(config.d_model, config.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(config.n_heads * hd, config.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        """Causal GQA over the cached and the new positions: query head h attends with key/value head
        h // (n_heads // n_kv_heads). Returns the output (batch, n_new, d_model) and the cache (k, v) of shape
        (batch, n_kv_heads, n_cached + n_new, head_dim), keys stored after RoPE.
        """
        cfg = self.config
        batch, n_new, _ = x.shape
        q = self.q_proj(x).view(batch, n_new, cfg.n_heads, cfg.hd).transpose(1, 2)
        k = self.k_proj(x).view(batch, n_new, cfg.n_kv_heads, cfg.hd).transpose(1, 2)
        v = self.v_proj(x).view(batch, n_new, cfg.n_kv_heads, cfg.hd).transpose(1, 2)
        cos, sin = rope_cos_sin(positions, cfg.hd, cfg.rope_base)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        group = cfg.n_heads // cfg.n_kv_heads
        mask = causal_mask(n_new, k.shape[2])
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1), attn_mask=mask
        )
        out = out.transpose(1, 2).reshape(batch, n_new, cfg.n_heads * cfg.hd)
        return self.o_proj(out), (k, v)


class MLP(nn.Module):
    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    """Pre-norm block: x = x + attn(attn_norm(x)); x = x + mlp(mlp_norm(x))."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_eps)
        self.attn = Attention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.rms_eps)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, past: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        attn_out, present = self.attn(self.attn_norm(x), positions, past)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, present


class DecoderLM(nn.Module):
    """embed -> n_layers DecoderBlock -> final RMSNorm -> lm_head (tied to embed when config.tie_embeddings)."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    def forward(self, ids: torch.Tensor, past: list[KVCache] | None = None) -> tuple[torch.Tensor, list[KVCache]]:
        """Logits (batch, n, vocab) for ids (batch, n) placed after the cached positions, and the new cache."""
        start = 0 if past is None else past[0][0].shape[2]
        positions = torch.arange(start, start + ids.shape[1])
        x = self.embed(ids)
        presents: list[KVCache] = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, positions, None if past is None else past[i])
            presents.append(present)
        return self.lm_head(self.norm(x)), presents


def init_weights(model: DecoderLM, std: float = 0.02) -> None:
    """GPT-2 style initialisation, in place: every nn.Linear and nn.Embedding weight ~ N(0, std), except the
    residual output projections (o_proj, down_proj) ~ N(0, std / sqrt(2 * n_layers)); every RMSNorm weight = 1.
    """
    residual_std = std / math.sqrt(2 * model.config.n_layers)
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                is_residual = name.rsplit(".", 1)[-1] in RESIDUAL_OUTPUTS
                module.weight.normal_(0.0, residual_std if is_residual else std)
            elif isinstance(module, RMSNorm):
                module.weight.fill_(1.0)


def count_parameters(config: DecoderConfig) -> int:
    """Parameters of DecoderLM(config) from the config alone: per layer q (d * H * hd), k and v (d * Hkv * hd each),
    o (H * hd * d), MLP 3 * d * d_ff, two norms 2 * d; plus the embedding V * d, the final norm d, and the lm_head
    V * d unless it is tied to the embedding.
    """
    d, hd = config.d_model, config.hd
    attention = 2 * d * config.n_heads * hd + 2 * d * config.n_kv_heads * hd
    layer = attention + 3 * d * config.d_ff + 2 * d
    embeddings = config.vocab_size * d * (1 if config.tie_embeddings else 2)
    return config.n_layers * layer + embeddings + d


def forward_flops_per_token(config: DecoderConfig, n_ctx: int) -> int:
    """Forward FLOPs of the matrix products for one token that attends to n_ctx keys: 2 per weight of every
    nn.Linear (attention and MLP projections of all layers, and the lm_head even when tied), plus 4 * n_ctx * H * hd
    per layer for q k^T and the weighted sum of v. The embedding lookup, norms and softmax are not counted.
    """
    if n_ctx < 1:
        raise ValueError("n_ctx must be >= 1")
    d, hd = config.d_model, config.hd
    linear_per_layer = 2 * d * config.n_heads * hd + 2 * d * config.n_kv_heads * hd + 3 * d * config.d_ff
    weights = config.n_layers * linear_per_layer + config.vocab_size * d
    return 2 * weights + config.n_layers * 4 * n_ctx * config.n_heads * hd


if __name__ == "__main__":
    llama3_8b = DecoderConfig(vocab_size=128256, d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8, d_ff=14336)
    print(f"Llama 3 8B parameters: {count_parameters(llama3_8b):,} (published 8,030,261,248)")

    small = DecoderConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    torch.manual_seed(0)
    model = DecoderLM(small).double()
    init_weights(model, std=0.2)
    ids = torch.randint(0, small.vocab_size, (1, 10))
    with torch.no_grad():
        full, _ = model(ids)
        logits, cache = model(ids[:, :6])
        steps = [logits]
        for t in range(6, 10):
            step, cache = model(ids[:, t : t + 1], cache)
            steps.append(step)
    print("decode with cache vs full forward, max |diff|:", (torch.cat(steps, dim=1) - full).abs().max().item())
    o_std = model.blocks[0].attn.o_proj.weight.std().item()
    print(f"o_proj std {o_std:.4f}, expected about {0.2 / math.sqrt(2 * small.n_layers):.4f}")
