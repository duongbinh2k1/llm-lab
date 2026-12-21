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
    raise NotImplementedError  # TODO


def sliding_window_mask(n_q: int, n_k: int, window: int) -> np.ndarray:
    """(n_q, n_k) bool: the query at absolute position i sees keys j with i - window < j <= i."""
    raise NotImplementedError  # TODO: absolute positions of the queries are the last n_q of n_k


def grouped_query_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True, window: int | None = None
) -> np.ndarray:
    """q (..., H, n_q, d); k, v (..., G, n_k, d); query head h uses KV head h // (H // G)."""
    raise NotImplementedError  # TODO


if __name__ == "__main__":
    kv = np.arange(2.0).reshape(2, 1, 1)  # two KV heads holding 0 and 1
    print(repeat_kv(kv, 3).ravel())  # expected: [0. 0. 0. 1. 1. 1.]
    print(sliding_window_mask(5, 5, 2).astype(int))  # expected: each row has its diagonal and the key just before
    rng = np.random.default_rng(0)
    q, k, v = rng.standard_normal((8, 4, 16)), rng.standard_normal((2, 4, 16)), rng.standard_normal((2, 4, 16))
    print(grouped_query_attention(q, k, v).shape)  # expected: (8, 4, 16)
