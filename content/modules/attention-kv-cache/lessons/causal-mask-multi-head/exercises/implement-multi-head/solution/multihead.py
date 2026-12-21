import numpy as np


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Scaled dot-product attention over the last two axes; mask is bool, True = may look. (Given, correct.)"""
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)) @ v


def causal_mask(n_q: int, n_k: int) -> np.ndarray:
    """(n_q, n_k) bool, True where the query may look at the key. (Given, correct.)"""
    return np.tril(np.ones((n_q, n_k), dtype=bool), k=n_k - n_q)


def split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    """(..., n, d_model) -> (..., n_heads, n, d_head); head h holds columns h*d_head .. (h+1)*d_head."""
    d_model = x.shape[-1]
    if d_model % n_heads != 0:
        raise ValueError(f"d_model = {d_model} is not divisible by n_heads = {n_heads}")
    return x.reshape(*x.shape[:-1], n_heads, d_model // n_heads).swapaxes(-3, -2)


def merge_heads(x: np.ndarray) -> np.ndarray:
    """(..., n_heads, n, d_head) -> (..., n, n_heads * d_head), the inverse of split_heads."""
    *lead, n_heads, n, d_head = x.shape
    return x.swapaxes(-3, -2).reshape(*lead, n, n_heads * d_head)


def multi_head_attention(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    n_heads: int,
    causal: bool = True,
) -> np.ndarray:
    """Project, split into heads, attend (causally if asked), merge, project out. Same shape as x."""
    q = split_heads(x @ w_q, n_heads)
    k = split_heads(x @ w_k, n_heads)
    v = split_heads(x @ w_v, n_heads)
    n = x.shape[-2]
    mask = causal_mask(n, n) if causal else None
    return merge_heads(attention(q, k, v, mask)) @ w_o


if __name__ == "__main__":
    x = np.arange(8.0).reshape(2, 4)  # two tokens: [0 1 2 3] and [4 5 6 7]
    heads = split_heads(x, 2)
    print(heads)  # expected: head 0 = [[0 1] [4 5]], head 1 = [[2 3] [6 7]]
    print(merge_heads(heads))  # expected: x again
    rng = np.random.default_rng(0)
    w = [rng.standard_normal((4, 4)) / 2 for _ in range(4)]
    print(multi_head_attention(x, *w, n_heads=2).shape)  # expected: (2, 4)
