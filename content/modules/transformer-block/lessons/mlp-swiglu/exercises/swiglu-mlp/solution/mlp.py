"""The SwiGLU MLP of a Llama-style decoder block: width rule, separate and fused gate/up projections, and the
parameter and FLOP budget of one layer computed from a config dict."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class LayerParams:
    attention: int  # q, k, v, o projections (and their biases if attention_bias)
    mlp: int  # gate, up, down projections
    norms: int  # the two RMSNorm weights of the layer
    total: int


@dataclass(frozen=True)
class LayerFlops:
    attn_proj: int  # forward FLOPs per token of the q, k, v, o matrix products
    attn_core: int  # forward FLOPs per token of q k^T and of the weighted sum of v over n_ctx keys
    mlp: int  # forward FLOPs per token of the three MLP matrix products
    total: int


class SwiGLUMLP(nn.Module):
    """down_proj(silu(gate_proj(x)) * up_proj(x)), three bias-free nn.Linear registered in the order gate_proj
    (d_model -> d_ff), up_proj (d_model -> d_ff), down_proj (d_ff -> d_model), the names Hugging Face Llama uses.
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        _check_sizes(d_model, d_ff)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu_forward(self, x)


class FusedSwiGLUMLP(nn.Module):
    """The same MLP with one gate_up_proj = nn.Linear(d_model, 2 * d_ff, bias=False) whose first d_ff output rows
    are the gate and the last d_ff rows the up projection (Phi-3 layout), then down_proj (d_ff -> d_model).
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        _check_sizes(d_model, d_ff)
        self.d_ff = d_ff
        self.gate_up_proj = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_swiglu_forward(self, x)


def _check_sizes(*sizes: int) -> None:
    if min(sizes) < 1:
        raise ValueError(f"sizes must be >= 1, got {sizes}")


def _int(config: Mapping[str, object], key: str, default: int | None = None) -> int:
    """config[key] as an int; a missing or None value gives default (KeyError when there is no default)."""
    value = config.get(key)
    if value is None:
        if default is None:
            raise KeyError(key)
        return default
    return int(value)  # type: ignore[call-overload]


def _attention_dims(config: Mapping[str, object]) -> tuple[int, int, int, int]:
    """(hidden_size, num_attention_heads, num_key_value_heads, head_dim) of a config dict, with the defaults
    num_key_value_heads = num_attention_heads and head_dim = hidden_size // num_attention_heads. ValueError if one
    of them is < 1.
    """
    d = _int(config, "hidden_size")
    heads = _int(config, "num_attention_heads")
    _check_sizes(d, heads)
    kv_heads = _int(config, "num_key_value_heads", heads)
    head_dim = _int(config, "head_dim", d // heads)
    _check_sizes(kv_heads, head_dim)
    return d, heads, kv_heads, head_dim


def llama_ffn_dim(d_model: int, multiple_of: int, ffn_dim_multiplier: float | None = None) -> int:
    """Hidden width of the Llama FeedForward: h = int(2 * 4 * d_model / 3); if ffn_dim_multiplier is not None,
    h = int(ffn_dim_multiplier * h); then round h UP to a multiple of multiple_of. ValueError if d_model < 1,
    multiple_of < 1 or ffn_dim_multiplier <= 0.
    """
    _check_sizes(d_model, multiple_of)
    hidden = int(2 * (4 * d_model) / 3)
    if ffn_dim_multiplier is not None:
        if ffn_dim_multiplier <= 0:
            raise ValueError("ffn_dim_multiplier must be > 0")
        hidden = int(ffn_dim_multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


def swiglu_forward(mlp: SwiGLUMLP, x: torch.Tensor) -> torch.Tensor:
    """down_proj(F.silu(gate_proj(x)) * up_proj(x)) for x of shape (..., d_model)."""
    return mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))


def fused_swiglu_forward(mlp: FusedSwiGLUMLP, x: torch.Tensor) -> torch.Tensor:
    """One matrix product for gate and up: gate, up = gate_up_proj(x).chunk(2, dim=-1); then
    down_proj(F.silu(gate) * up).
    """
    gate, up = mlp.gate_up_proj(x).chunk(2, dim=-1)
    return mlp.down_proj(F.silu(gate) * up)


def fuse_gate_up(mlp: SwiGLUMLP) -> FusedSwiGLUMLP:
    """A new FusedSwiGLUMLP computing the same function: gate_up_proj.weight = cat([gate, up], dim=0), down_proj
    copied. Same dtype as mlp; the result shares no storage with mlp, and mlp is not modified.
    """
    d_ff, d_model = mlp.gate_proj.weight.shape
    with torch.device("meta"):  # no memory and no draw from the global RNG for weights replaced right below
        fused = FusedSwiGLUMLP(d_model, d_ff)
    fused.gate_up_proj.weight = nn.Parameter(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0).detach())
    fused.down_proj.weight = nn.Parameter(mlp.down_proj.weight.detach().clone())
    return fused


def split_gate_up(fused: FusedSwiGLUMLP) -> SwiGLUMLP:
    """Inverse of fuse_gate_up: a new SwiGLUMLP whose gate_proj and up_proj are the two halves of gate_up_proj,
    down_proj copied. Same dtype as fused; the result shares no storage with fused, and fused is not modified.
    """
    two_d_ff, d_model = fused.gate_up_proj.weight.shape
    d_ff = two_d_ff // 2
    with torch.device("meta"):
        mlp = SwiGLUMLP(d_model, d_ff)
    gate_up = fused.gate_up_proj.weight.detach()
    mlp.gate_proj.weight = nn.Parameter(gate_up[:d_ff].clone())
    mlp.up_proj.weight = nn.Parameter(gate_up[d_ff:].clone())
    mlp.down_proj.weight = nn.Parameter(fused.down_proj.weight.detach().clone())
    return mlp


def layer_param_counts(config: Mapping[str, object]) -> LayerParams:
    """Parameters of one Llama-style decoder layer from a config dict (hidden_size, intermediate_size,
    num_attention_heads, optional num_key_value_heads defaulting to the attention heads, optional head_dim
    defaulting to hidden_size // num_attention_heads, optional attention_bias defaulting to False).
    attention = d * H * hd (q) + 2 * d * Hkv * hd (k, v) + H * hd * d (o), plus H * hd + 2 * Hkv * hd biases when
    attention_bias; mlp = 3 * d * d_ff; norms = 2 * d. ValueError if a size is < 1.
    """
    d, heads, kv_heads, head_dim = _attention_dims(config)
    d_ff = _int(config, "intermediate_size")
    _check_sizes(d_ff)
    attention = 2 * d * heads * head_dim + 2 * d * kv_heads * head_dim
    if config.get("attention_bias"):
        attention += heads * head_dim + 2 * kv_heads * head_dim
    mlp = 3 * d * d_ff
    norms = 2 * d
    return LayerParams(attention=attention, mlp=mlp, norms=norms, total=attention + mlp + norms)


def layer_flops_per_token(config: Mapping[str, object], n_ctx: int) -> LayerFlops:
    """Forward FLOPs (one multiply-add = 2 FLOPs) of one layer for one token that attends to n_ctx keys:
    attn_proj = 2 * (q, k, v, o weight count, biases excluded); attn_core = 2 * n_ctx * H * hd for the scores
    plus 2 * n_ctx * H * hd for the weighted sum of values; mlp = 2 * 3 * d * d_ff. Norms, softmax and the
    activation are not counted. ValueError if n_ctx < 1 or a size is < 1.
    """
    if n_ctx < 1:
        raise ValueError(f"n_ctx must be >= 1, got {n_ctx}")
    params = layer_param_counts({**config, "attention_bias": False})
    _, heads, _, head_dim = _attention_dims(config)
    attn_proj = 2 * params.attention
    attn_core = 4 * n_ctx * heads * head_dim
    mlp = 2 * params.mlp
    return LayerFlops(attn_proj=attn_proj, attn_core=attn_core, mlp=mlp, total=attn_proj + attn_core + mlp)


def mlp_flop_fraction(config: Mapping[str, object], n_ctx: int) -> float:
    """Share of the layer's forward FLOPs per token (layer_flops_per_token) spent in the MLP."""
    flops = layer_flops_per_token(config, n_ctx)
    return flops.mlp / flops.total
