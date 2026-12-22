"""Absolute and relative position encodings in NumPy: the sinusoidal table of Vaswani et al. (2017) and its offset
rotation, single-head attention with a permutation check, ALiBi slopes and biases (Press et al., 2022), and the
relative-position buckets of T5."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_BASE = 10000.0
T5_NUM_BUCKETS = 32
T5_MAX_DISTANCE = 128
ALIBI_MAX_EXPONENT = 8.0  # slopes of n heads start at 2 ** (-ALIBI_MAX_EXPONENT / n)


def as_finite_2d(name: str, values: object) -> np.ndarray:
    """A float64 copy of values; ValueError if it is not a non-empty 2-D finite array."""
    arr = np.array(values, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a non-empty finite 2-D array")
    return arr


def _check_dims(d_model: int, base: float) -> None:
    if d_model < 2 or d_model % 2 != 0:
        raise ValueError(f"d_model must be even and >= 2, got {d_model}")
    if not base > 1.0:
        raise ValueError(f"base must be > 1, got {base}")


def sinusoidal_frequencies(d_model: int, base: float = DEFAULT_BASE) -> np.ndarray:
    """Angular frequencies w_i = base ** (-2 i / d_model) for i = 0 .. d_model/2 - 1, float64, shape (d_model // 2,).
    ValueError if d_model is odd or < 2, or base <= 1.
    """
    _check_dims(d_model, base)
    return base ** (-2.0 * np.arange(d_model // 2) / d_model)


def sinusoidal_table(n_positions: int, d_model: int, base: float = DEFAULT_BASE) -> np.ndarray:
    """Table PE of shape (n_positions, d_model): PE[p, 2i] = sin(p w_i), PE[p, 2i + 1] = cos(p w_i), float64.
    ValueError if n_positions < 1 or the dimensions are invalid (see sinusoidal_frequencies).
    """
    if n_positions < 1:
        raise ValueError(f"n_positions must be >= 1, got {n_positions}")
    angles = np.arange(n_positions, dtype=np.float64)[:, None] * sinusoidal_frequencies(d_model, base)
    table = np.empty((n_positions, d_model), dtype=np.float64)
    table[:, 0::2] = np.sin(angles)
    table[:, 1::2] = np.cos(angles)
    return table


def offset_matrix(k: int, d_model: int, base: float = DEFAULT_BASE) -> np.ndarray:
    """Matrix M_k of shape (d_model, d_model) with PE[p + k] = M_k @ PE[p] for every p: block diagonal, block i
    (rows and columns 2i, 2i + 1) is [[cos(k w_i), sin(k w_i)], [-sin(k w_i), cos(k w_i)]]. k may be negative.
    ValueError for invalid dimensions or base (see sinusoidal_frequencies).
    """
    omega = sinusoidal_frequencies(d_model, base)
    cos, sin = np.cos(k * omega), np.sin(k * omega)
    m = np.zeros((d_model, d_model), dtype=np.float64)
    even = np.arange(0, d_model, 2)
    m[even, even] = cos
    m[even, even + 1] = sin
    m[even + 1, even] = -sin
    m[even + 1, even + 1] = cos
    return m


def attention(
    x: object, w_q: object, w_k: object, w_v: object, causal: bool = False, bias: object | None = None
) -> np.ndarray:
    """Single-head attention softmax(Q K^T / sqrt(d_k) + bias) V with Q = x w_q, K = x w_k, V = x w_v.
    x is (n, d), w_q and w_k are (d, d_k), w_v is (d, d_v); bias, if given, is (n, n) and may hold -inf. With causal,
    query i sees keys j <= i. Softmax subtracts the row max. Returns (n, d_v). ValueError on bad shapes, non-finite
    x and weights, a NaN in bias, or a query row whose scores are all -inf after the bias and the causal mask.
    """
    xs = as_finite_2d("x", x)
    wq, wk, wv = as_finite_2d("w_q", w_q), as_finite_2d("w_k", w_k), as_finite_2d("w_v", w_v)
    n, d = xs.shape
    if wq.shape[0] != d or wk.shape[0] != d or wv.shape[0] != d or wq.shape[1] != wk.shape[1]:
        raise ValueError("weight shapes do not match x")
    scores = (xs @ wq) @ (xs @ wk).T / math.sqrt(wq.shape[1])
    if bias is not None:
        b = np.array(bias, dtype=np.float64)
        if b.shape != (n, n) or np.isnan(b).any():
            raise ValueError(f"bias must have shape {(n, n)} and no NaN")
        scores = scores + b
    if causal:
        scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
    if np.isneginf(scores).all(axis=1).any():
        raise ValueError("a query row has no visible key (all scores are -inf)")
    scores = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ (xs @ wv)


def permutation_gap(x: object, perm: object, w_q: object, w_k: object, w_v: object, causal: bool = False) -> float:
    """max |attention(x[perm]) - attention(x)[perm]| (same weights and causal flag). It is ~1e-15 without a causal mask
    (attention is permutation-equivariant) and large with one. ValueError if perm is not an integer array that is a
    permutation of range(n).
    """
    xs = as_finite_2d("x", x)
    p = np.array(perm)
    n = xs.shape[0]
    if not np.issubdtype(p.dtype, np.integer) or p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("perm must be a permutation of range(n)")
    permuted = attention(xs[p], w_q, w_k, w_v, causal=causal)
    original = attention(xs, w_q, w_k, w_v, causal=causal)
    return float(np.abs(permuted - original[p]).max())


def _slopes_power_of_two(n_heads: int) -> list[float]:
    """Slopes for a power-of-two n_heads: start ** 1, start ** 2, ..., start ** n_heads with
    start = 2 ** (-ALIBI_MAX_EXPONENT / n_heads), so the last slope is 2 ** -8.
    """
    start = 2.0 ** (-ALIBI_MAX_EXPONENT / n_heads)
    return [start ** (i + 1) for i in range(n_heads)]


def alibi_slopes(n_heads: int) -> np.ndarray:
    """ALiBi head slopes, float64 (n_heads,). For a power of two n: the geometric sequence that starts at 2**(-8/n)
    with that same ratio (_slopes_power_of_two). Otherwise, with c the largest power of two below n: the c slopes for
    c heads followed by the first n - c entries of alibi_slopes(2c)[0::2]. ValueError if n_heads < 1.
    """
    if n_heads < 1:
        raise ValueError(f"n_heads must be >= 1, got {n_heads}")
    if n_heads & (n_heads - 1) == 0:
        return np.array(_slopes_power_of_two(n_heads), dtype=np.float64)
    closest = 2 ** math.floor(math.log2(n_heads))
    extra = alibi_slopes(2 * closest)[0::2][: n_heads - closest]
    return np.concatenate([np.array(_slopes_power_of_two(closest)), extra])


def alibi_bias(n_heads: int, n_q: int, n_k: int) -> np.ndarray:
    """ALiBi bias with the causal mask, float64 (n_heads, n_q, n_k). Queries are the last n_q of n_k positions: query
    row r sits at absolute position i = r + n_k - n_q. Entry [h, r, j] is slopes[h] * (j - i) for j <= i and -inf for
    j > i. ValueError if n_q < 1 or n_q > n_k (and n_heads < 1 through alibi_slopes).
    """
    slopes = alibi_slopes(n_heads)
    if n_q < 1 or n_q > n_k:
        raise ValueError(f"need 1 <= n_q <= n_k, got n_q={n_q}, n_k={n_k}")
    q_pos = np.arange(n_q)[:, None] + (n_k - n_q)
    k_pos = np.arange(n_k)[None, :]
    distance = (k_pos - q_pos).astype(np.float64)
    bias = slopes[:, None, None] * distance[None]
    return np.where((k_pos <= q_pos)[None], bias, -np.inf)


def t5_relative_bucket(
    relative_position: object,
    bidirectional: bool = True,
    num_buckets: int = T5_NUM_BUCKETS,
    max_distance: int = T5_MAX_DISTANCE,
) -> np.ndarray:
    """T5 bucket of each relative position (key position - query position), int64 array of the same shape.
    If bidirectional: num_buckets is halved and positive offsets add num_buckets (the halved value); the distance is
    |rel|. Otherwise the distance is max(-rel, 0) (future keys fall in bucket 0). With max_exact = num_buckets // 2
    (after halving): a distance below max_exact is its own bucket; from max_exact upwards it goes to
    max_exact + int(log(distance / max_exact) / log(max_distance / max_exact) * (num_buckets - max_exact)),
    computed in float64 and truncated, capped at num_buckets - 1. ValueError if relative_position is empty or not
    integer-valued, num_buckets < 4 or max_distance <= max_exact.
    """
    rel = np.array(relative_position)
    if rel.size == 0 or not np.issubdtype(rel.dtype, np.integer):
        raise ValueError("relative_position must be a non-empty integer array")
    rel = rel.astype(np.int64)
    if num_buckets < 4:
        raise ValueError(f"num_buckets must be >= 4, got {num_buckets}")
    buckets = np.zeros(rel.shape, dtype=np.int64)
    n_buckets = num_buckets
    if bidirectional:
        n_buckets = num_buckets // 2
        buckets += (rel > 0) * n_buckets
        distance = np.abs(rel)
    else:
        distance = -np.minimum(rel, 0)
    max_exact = n_buckets // 2
    if max_distance <= max_exact:
        raise ValueError(f"max_distance must exceed {max_exact}, got {max_distance}")
    is_small = distance < max_exact
    safe = np.where(is_small, max_exact, distance).astype(np.float64)
    scaled = np.log(safe / max_exact) / math.log(max_distance / max_exact) * (n_buckets - max_exact)
    large = np.minimum(max_exact + scaled.astype(np.int64), n_buckets - 1)
    return buckets + np.where(is_small, distance, large)
