import numpy as np


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Scaled dot-product attention over the last two axes; mask is bool, True = may look. (Given, correct.)"""
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)) @ v


def repeat_kv(x: np.ndarray, n_rep: int) -> np.ndarray:
    """(..., G, n, d) -> (..., G * n_rep, n, d); head h of the result is KV head h // n_rep."""
    return np.repeat(x, n_rep, axis=-3)


def sliding_window_mask(n_q: int, n_k: int, window: int) -> np.ndarray:
    """(n_q, n_k) bool: the query at absolute position i sees keys j with i - window < j <= i."""
    pos_q = np.arange(n_q)[:, None] + (n_k - n_q)
    pos_k = np.arange(n_k)[None, :]
    return (pos_k <= pos_q) & (pos_k > pos_q - window)


def grouped_query_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True, window: int | None = None
) -> np.ndarray:
    """q (..., H, n_q, d); k, v (..., G, n_k, d); query head h uses KV head h // (H // G)."""
    n_heads, n_q = q.shape[-3], q.shape[-2]
    n_groups, n_k = k.shape[-3], k.shape[-2]
    if n_heads % n_groups != 0:
        raise ValueError(f"{n_heads} query heads cannot be split into {n_groups} groups")
    if window is not None and not causal:
        raise ValueError("a sliding window only makes sense with causal attention")
    mask = None
    if causal:
        mask = sliding_window_mask(n_q, n_k, window if window is not None else n_k)
    # Group the query heads instead of copying K and V: (..., G, H/G, n_q, d) against (..., G, 1, n_k, d).
    grouped = q.reshape(*q.shape[:-3], n_groups, n_heads // n_groups, n_q, q.shape[-1])
    out = attention(grouped, k[..., :, None, :, :], v[..., :, None, :, :], mask)
    return out.reshape(*q.shape[:-1], v.shape[-1])


if __name__ == "__main__":
    kv = np.arange(2.0).reshape(2, 1, 1)  # two KV heads holding 0 and 1
    print(repeat_kv(kv, 3).ravel())  # expected: [0. 0. 0. 1. 1. 1.]
    print(sliding_window_mask(5, 5, 2).astype(int))  # expected: each row has its diagonal and the key just before
    rng = np.random.default_rng(0)
    q, k, v = rng.standard_normal((8, 4, 16)), rng.standard_normal((2, 4, 16)), rng.standard_normal((2, 4, 16))
    print(grouped_query_attention(q, k, v).shape)  # expected: (8, 4, 16)
