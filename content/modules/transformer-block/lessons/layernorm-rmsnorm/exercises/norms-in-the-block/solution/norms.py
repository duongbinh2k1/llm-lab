"""Normalization inside a decoder block: RMSNorm as Llama and Gemma compute it, LayerNorm, fused add + norm,
accumulation error of the mean square, and what the norms of a real model cost in parameters and bytes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

QK_NORM_KINDS = (None, "head", "full")  # no QK-norm, one norm of size head_dim (Qwen3), whole projection (OLMo 2)


@dataclass(frozen=True)
class AddNormResult:
    normed: torch.Tensor  # input of the next sublayer, dtype of x
    residual: torch.Tensor  # updated residual stream x + residual, dtype of x


class RMSNorm(nn.Module):
    """RMSNorm layer; with offset=True it is Gemma's variant (weight initialised to zeros, scale 1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-5, offset: bool = False) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.eps = eps
        self.offset = offset
        self.weight = nn.Parameter(torch.zeros(dim) if offset else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.offset:
            return gemma_rms_norm(x, self.weight, self.eps)
        return rms_norm(x, self.weight, self.eps)


def _check_last_dim(x: torch.Tensor, weight: torch.Tensor) -> None:
    if x.ndim < 1 or weight.ndim != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"weight of shape {tuple(weight.shape)} does not match input of shape {tuple(x.shape)}")


def _check_eps(eps: float) -> None:
    if not eps > 0:
        raise ValueError(f"eps must be > 0, got {eps}")


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RMSNorm exactly as Hugging Face LlamaRMSNorm: h = x.float(); h = h * rsqrt(mean(h**2, last dim) + eps);
    return weight * h.to(x.dtype). The normalization runs in float32 (float64 stays float64), the cast back to the
    input dtype happens BEFORE the multiplication by weight. ValueError if weight is not of shape (x.shape[-1],) or
    eps <= 0.
    """
    _check_last_dim(x, weight)
    _check_eps(eps)
    h = x.to(torch.promote_types(x.dtype, torch.float32))
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(x.dtype)


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm as Hugging Face GemmaRMSNorm: the stored weight is an offset from 1 (initialised to zeros), and the
    multiplication happens in float32 before the single cast: h = x.float(); h = h * rsqrt(mean(h**2) + eps);
    return (h * (1 + weight.float())).to(x.dtype). Same errors as rms_norm.
    """
    _check_last_dim(x, weight)
    _check_eps(eps)
    compute = torch.promote_types(x.dtype, torch.float32)
    h = x.to(compute)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + weight.to(compute))).to(x.dtype)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over the last dim computed in float32: h = x.float(); h = (h - mean) / sqrt(var + eps) with the
    population variance (two passes: mean first, then mean of squared deviations); return
    (h * weight.float() + bias.float()).to(x.dtype). ValueError if weight or bias is not (x.shape[-1],), eps <= 0.
    """
    _check_last_dim(x, weight)
    _check_last_dim(x, bias)
    _check_eps(eps)
    compute = torch.promote_types(x.dtype, torch.float32)
    h = x.to(compute)
    centered = h - h.mean(-1, keepdim=True)
    h = centered * torch.rsqrt(centered.pow(2).mean(-1, keepdim=True) + eps)
    return (h * weight.to(compute) + bias.to(compute)).to(x.dtype)


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> AddNormResult:
    """One kernel's worth of work, as vLLM's fused_add_rms_norm: s = x.float() + residual.float(); the new residual
    is s.to(x.dtype); the normalized output is weight * (s * rsqrt(mean(s**2) + eps)).to(x.dtype), i.e. the norm
    is taken from the float32 sum, not from the rounded residual. Inputs are not modified. ValueError if x and
    residual differ in shape or dtype, or for the errors of rms_norm.
    """
    if x.shape != residual.shape or x.dtype != residual.dtype:
        raise ValueError("x and residual must have the same shape and dtype")
    _check_last_dim(x, weight)
    _check_eps(eps)
    compute = torch.promote_types(x.dtype, torch.float32)
    s = x.to(compute) + residual.to(compute)
    normed = weight * (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return AddNormResult(normed=normed, residual=s.to(x.dtype))


def sequential_mean_square(x: torch.Tensor, acc_dtype: torch.dtype) -> float:
    """Mean of x**2 for a 1-D tensor, accumulated left to right in acc_dtype as a naive kernel would:
    s = 0 (acc_dtype); for each element v: v_a = v.to(acc_dtype); s = s + v_a * v_a, every product and every sum
    rounded to acc_dtype. Returns float(s) / len(x) (the division in Python float). ValueError if x is not 1-D or
    is empty, or acc_dtype is not a floating dtype.
    """
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("x must be a non-empty 1-D tensor")
    if not acc_dtype.is_floating_point:
        raise ValueError(f"acc_dtype must be a floating dtype, got {acc_dtype}")
    values = x.to(acc_dtype)
    total = torch.zeros((), dtype=acc_dtype)
    for v in values:
        total = total + v * v
    return float(total) / x.numel()


def _int(config: Mapping[str, object], key: str, default: int | None = None) -> int:
    """config[key] as an int; a missing or None value gives default (KeyError when there is no default)."""
    value = config.get(key)
    if value is None:
        if default is None:
            raise KeyError(key)
        return default
    return int(value)  # type: ignore[call-overload]


def norm_param_count(config: Mapping[str, object]) -> int:
    """Number of normalization parameters of a decoder-only model described by a config dict with keys
    hidden_size, num_hidden_layers, num_attention_heads, optional num_key_value_heads (default: attention heads),
    head_dim (default hidden_size // num_attention_heads), norms_per_layer (default 2), qk_norm (None, "head":
    one weight of size head_dim for q and one for k per layer, "full": weights of size heads * head_dim and
    kv_heads * head_dim per layer) and norm_bias (default False; True for LayerNorm with a bias, doubling every
    hidden-size and QK norm). One final norm of size hidden_size is always added. ValueError on an unknown qk_norm
    or a non-positive size.
    """
    d = _int(config, "hidden_size")
    layers = _int(config, "num_hidden_layers")
    heads = _int(config, "num_attention_heads")
    kv_heads = _int(config, "num_key_value_heads", heads)
    head_dim = _int(config, "head_dim", d // max(heads, 1))
    per_layer_norms = _int(config, "norms_per_layer", 2)
    qk_norm = config.get("qk_norm")
    if min(d, layers, heads, kv_heads, head_dim) < 1 or per_layer_norms < 0:
        raise ValueError("sizes must be positive")
    if qk_norm not in QK_NORM_KINDS:
        raise ValueError(f"unknown qk_norm {qk_norm!r}")
    per_layer = per_layer_norms * d
    if qk_norm == "head":
        per_layer += 2 * head_dim
    elif qk_norm == "full":
        per_layer += (heads + kv_heads) * head_dim
    factor = 2 if config.get("norm_bias", False) else 1
    return factor * (layers * per_layer + d)


def norm_traffic_bytes(n_tokens: int, d: int, dtype_bytes: int, fused: bool) -> int:
    """Bytes moved between memory and the chip to compute residual = x + residual and normed = norm(residual) for
    n_tokens rows of width d. Unfused: an add kernel (read x and residual, write residual) then a norm kernel (read
    residual and the weight, write normed): 5 * n * d + d elements. Fused: read x, residual and the weight, write
    residual and normed: 4 * n * d + d elements. Times dtype_bytes. ValueError if a size is < 1.
    """
    if min(n_tokens, d, dtype_bytes) < 1:
        raise ValueError("sizes must be >= 1")
    rows = 4 if fused else 5
    return (rows * n_tokens * d + d) * dtype_bytes
