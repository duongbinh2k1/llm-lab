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
    raise NotImplementedError


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm as Hugging Face GemmaRMSNorm: the stored weight is an offset from 1 (initialised to zeros), and the
    multiplication happens in float32 before the single cast: h = x.float(); h = h * rsqrt(mean(h**2) + eps);
    return (h * (1 + weight.float())).to(x.dtype). Same errors as rms_norm.
    """
    raise NotImplementedError


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over the last dim computed in float32: h = x.float(); h = (h - mean) / sqrt(var + eps) with the
    population variance (two passes: mean first, then mean of squared deviations); return
    (h * weight.float() + bias.float()).to(x.dtype). ValueError if weight or bias is not (x.shape[-1],), eps <= 0.
    """
    raise NotImplementedError


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> AddNormResult:
    """One kernel's worth of work, as vLLM's fused_add_rms_norm: s = x.float() + residual.float(); the new residual
    is s.to(x.dtype); the normalized output is weight * (s * rsqrt(mean(s**2) + eps)).to(x.dtype), i.e. the norm
    is taken from the float32 sum, not from the rounded residual. Inputs are not modified. ValueError if x and
    residual differ in shape or dtype, or for the errors of rms_norm.
    """
    raise NotImplementedError


def sequential_mean_square(x: torch.Tensor, acc_dtype: torch.dtype) -> float:
    """Mean of x**2 for a 1-D tensor, accumulated left to right in acc_dtype as a naive kernel would:
    s = 0 (acc_dtype); for each element v: v_a = v.to(acc_dtype); s = s + v_a * v_a, every product and every sum
    rounded to acc_dtype. Returns float(s) / len(x) (the division in Python float). ValueError if x is not 1-D or
    is empty, or acc_dtype is not a floating dtype.
    """
    raise NotImplementedError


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
    raise NotImplementedError


def norm_traffic_bytes(n_tokens: int, d: int, dtype_bytes: int, fused: bool) -> int:
    """Bytes moved between memory and the chip to compute residual = x + residual and normed = norm(residual) for
    n_tokens rows of width d. Unfused: an add kernel (read x and residual, write residual) then a norm kernel (read
    residual and the weight, write normed): 5 * n * d + d elements. Fused: read x, residual and the weight, write
    residual and normed: 4 * n * d + d elements. Times dtype_bytes. ValueError if a size is < 1.
    """
    raise NotImplementedError
