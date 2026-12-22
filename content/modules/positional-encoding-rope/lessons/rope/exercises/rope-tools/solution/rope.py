"""Rotary position embedding (RoPE; Su et al., 2021) in NumPy: frequencies, the interleaved layout of the original
and Meta code, the split-halves layout of Hugging Face (rotate_half), the weight permutation between them, the
relative-offset property, and the context-extension rules (linear position interpolation, NTK-aware base, YaRN
attention factor, Llama 3.1 frequency bands)."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_BASE = 10000.0
LAYOUTS = ("interleaved", "half")
YARN_MSCALE = 0.1  # sqrt(1/t) = YARN_MSCALE * ln(factor) + 1
LLAMA3_FACTOR = 8.0
LLAMA3_LOW_FREQ_FACTOR = 1.0
LLAMA3_HIGH_FREQ_FACTOR = 4.0
LLAMA3_ORIGINAL_MAX_POSITIONS = 8192


def _check_head_dim(head_dim: int) -> None:
    if head_dim < 2 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even and >= 2, got {head_dim}")


def as_positions(positions: object) -> np.ndarray:
    """A float64 copy of a non-empty finite 1-D array of positions; ValueError otherwise."""
    pos = np.array(positions, dtype=np.float64)
    if pos.ndim != 1 or pos.size == 0 or not np.isfinite(pos).all():
        raise ValueError("positions must be a non-empty finite 1-D array")
    return pos


def as_inv_freq(inv_freq: object) -> np.ndarray:
    """A float64 copy of a non-empty 1-D array of positive finite frequencies; ValueError otherwise."""
    freq = np.array(inv_freq, dtype=np.float64)
    if freq.ndim != 1 or freq.size == 0 or not np.isfinite(freq).all() or (freq <= 0).any():
        raise ValueError("inv_freq must be a non-empty 1-D array of positive finite values")
    return freq


def rope_inv_freq(head_dim: int, base: float = DEFAULT_BASE) -> np.ndarray:
    """theta_i = base ** (-(2 i) / head_dim) for i = 0 .. head_dim/2 - 1, float64 (head_dim // 2,).
    ValueError if head_dim is odd or < 2, or base <= 1.
    """
    _check_head_dim(head_dim)
    if not base > 1.0:
        raise ValueError(f"base must be > 1, got {base}")
    return base ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)


def rope_angles(positions: object, inv_freq: object) -> np.ndarray:
    """Angles positions[:, None] * inv_freq[None, :], float64 (n, len(inv_freq))."""
    return as_positions(positions)[:, None] * as_inv_freq(inv_freq)[None, :]


def _cos_sin(x: object, positions: object, inv_freq: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.array(x, dtype=np.float64)
    angles = rope_angles(positions, inv_freq)
    if arr.ndim < 2 or not np.isfinite(arr).all():
        raise ValueError("x must be a finite array of shape (..., n, head_dim)")
    if arr.shape[-2] != angles.shape[0] or arr.shape[-1] != 2 * angles.shape[1]:
        raise ValueError(f"x shape {arr.shape} does not match positions {angles.shape[0]} and head_dim")
    return arr, np.cos(angles), np.sin(angles)


def apply_rope_interleaved(x: object, positions: object, inv_freq: object) -> np.ndarray:
    """Rotate pairs (x[..., 2i], x[..., 2i + 1]) of x (..., n, head_dim) at row t by positions[t] * inv_freq[i]:
    (a, b) -> (a cos - b sin, a sin + b cos). Layout of the RoPE paper and of Meta's reference code. Returns a new
    float64 array. ValueError if x is not finite or its last two dims do not match (n, 2 * len(inv_freq)).
    """
    arr, cos, sin = _cos_sin(x, positions, inv_freq)
    a, b = arr[..., 0::2], arr[..., 1::2]
    out = np.empty_like(arr)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


def apply_rope_half(x: object, positions: object, inv_freq: object) -> np.ndarray:
    """Same rotation with pairs (x[..., i], x[..., i + head_dim/2]): x * cat(cos, cos) + rotate_half(x) * cat(sin, sin)
    with rotate_half(x) = cat(-x2, x1), as in Hugging Face's Llama. Same contract as apply_rope_interleaved.
    """
    arr, cos, sin = _cos_sin(x, positions, inv_freq)
    half = arr.shape[-1] // 2
    x1, x2 = arr[..., :half], arr[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def apply_rope(x: object, positions: object, inv_freq: object, layout: str = "half") -> np.ndarray:
    """apply_rope_interleaved or apply_rope_half by layout ("interleaved" or "half"); ValueError for another layout."""
    if layout == "interleaved":
        return apply_rope_interleaved(x, positions, inv_freq)
    if layout == "half":
        return apply_rope_half(x, positions, inv_freq)
    raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")


def _check_weight(w: object, n_heads: int) -> np.ndarray:
    arr = np.array(w, dtype=np.float64)
    if n_heads < 1 or arr.ndim != 2 or arr.shape[0] % (2 * n_heads) != 0:
        raise ValueError("w must be 2-D with rows divisible by 2 * n_heads (n_heads >= 1)")
    return arr


def interleaved_to_half(w: object, n_heads: int) -> np.ndarray:
    """Reorder the rows of a q or k projection weight (out_features, in_features) so that the half layout gives the
    same scores as the interleaved layout did, as the `permute` of Hugging Face's convert_llama_weights_to_hf.
    Inside each head (head_dim = out_features / n_heads consecutive rows), the even rows 0, 2, 4, ... come first in
    order, then the odd rows 1, 3, 5, ...; heads keep their order. Returns a new array. ValueError if rows are not divisible by
    2 * n_heads, w is not 2-D or n_heads < 1.
    """
    arr = _check_weight(w, n_heads)
    out_dim, in_dim = arr.shape
    return arr.reshape(n_heads, out_dim // n_heads // 2, 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)


def half_to_interleaved(w: object, n_heads: int) -> np.ndarray:
    """Inverse of interleaved_to_half: interleaved_to_half(half_to_interleaved(w, h), h) == w. Same errors."""
    arr = _check_weight(w, n_heads)
    out_dim, in_dim = arr.shape
    return arr.reshape(n_heads, 2, out_dim // n_heads // 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)


def rope_score(q: object, k: object, m: float, n: float, inv_freq: object, layout: str = "half") -> float:
    """Dot product of q rotated at position m and k rotated at position n (q and k are 1-D head vectors)."""
    qr = apply_rope(np.array(q, dtype=np.float64)[None, :], [m], inv_freq, layout)
    kr = apply_rope(np.array(k, dtype=np.float64)[None, :], [n], inv_freq, layout)
    return float(qr[0] @ kr[0])


def rope_score_by_offset(q: object, k: object, offset: float, inv_freq: object, layout: str = "half") -> float:
    """q . R(offset) k with q unrotated: equals rope_score(q, k, m, m + offset, ...) for every m."""
    kr = apply_rope(np.array(k, dtype=np.float64)[None, :], [offset], inv_freq, layout)
    return float(np.array(q, dtype=np.float64) @ kr[0])


def linear_scaled_inv_freq(inv_freq: object, factor: float) -> np.ndarray:
    """Position interpolation (Chen et al., 2023) as frequencies: inv_freq / factor, the same angles as positions /
    factor. ValueError if factor < 1 or inv_freq is invalid (as as_inv_freq).
    """
    if not factor >= 1.0:
        raise ValueError(f"factor must be >= 1, got {factor}")
    return as_inv_freq(inv_freq) / factor


def ntk_aware_base(base: float, factor: float, head_dim: int) -> float:
    """NTK-aware base b' = base * factor ** (head_dim / (head_dim - 2)) (YaRN paper, appendix A.2). ValueError if
    base <= 1, factor < 1 or head_dim is odd or < 4.
    """
    if head_dim < 4 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even and >= 4, got {head_dim}")
    if not base > 1.0 or not factor >= 1.0:
        raise ValueError("need base > 1 and factor >= 1")
    return base * factor ** (head_dim / (head_dim - 2))


def yarn_attention_factor(factor: float) -> float:
    """YaRN's sqrt(1/t) = 0.1 * ln(factor) + 1 for factor > 1, else 1.0. It multiplies cos and sin, so the logits grow
    by its square. ValueError if factor <= 0.
    """
    if not factor > 0.0:
        raise ValueError(f"factor must be > 0, got {factor}")
    return 1.0 if factor <= 1.0 else YARN_MSCALE * math.log(factor) + 1.0


def llama3_inv_freq(
    inv_freq: object,
    factor: float = LLAMA3_FACTOR,
    low_freq_factor: float = LLAMA3_LOW_FREQ_FACTOR,
    high_freq_factor: float = LLAMA3_HIGH_FREQ_FACTOR,
    original_max_position_embeddings: int = LLAMA3_ORIGINAL_MAX_POSITIONS,
) -> np.ndarray:
    """Llama 3.1 frequency scaling (rope_type "llama3"). With wavelen = 2 pi / inv_freq, L = original max positions,
    low = L / low_freq_factor and high = L / high_freq_factor: wavelen < high keeps inv_freq; wavelen > low gives
    inv_freq / factor; otherwise (high <= wavelen <= low) with s = (L / wavelen - low_freq_factor) /
    (high_freq_factor - low_freq_factor) gives (1 - s) * inv_freq / factor + s * inv_freq. float64, new array.
    ValueError if factor < 1, low_freq_factor <= 0, high_freq_factor <= low_freq_factor or L < 1.
    """
    freq = as_inv_freq(inv_freq)
    if not factor >= 1.0 or not low_freq_factor > 0.0 or not high_freq_factor > low_freq_factor:
        raise ValueError("need factor >= 1 and 0 < low_freq_factor < high_freq_factor")
    if original_max_position_embeddings < 1:
        raise ValueError("original_max_position_embeddings must be >= 1")
    length = float(original_max_position_embeddings)
    wavelen = 2.0 * math.pi / freq
    low_wavelen = length / low_freq_factor
    high_wavelen = length / high_freq_factor
    smooth = (length / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    medium = (1.0 - smooth) * freq / factor + smooth * freq
    out = np.where(wavelen > low_wavelen, freq / factor, freq)
    return np.where((wavelen >= high_wavelen) & (wavelen <= low_wavelen), medium, out)
