"""Count-based and predictive word embeddings: window co-occurrence counts, PPMI with context-distribution
smoothing, truncated-SVD embeddings, skip-gram with negative sampling (sampled and expected objectives), and
3CosAdd analogies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SGNSResult:
    loss: float  # objective value (see each function)
    grad_w: np.ndarray  # gradient with respect to W, same shape as W
    grad_c: np.ndarray  # gradient with respect to C, same shape as C


def as_ids(name: str, ids: object, vocab_size: int) -> np.ndarray:
    """An int64 copy of ids (any shape) with every id in [0, vocab_size); ValueError otherwise."""
    arr = np.array(ids)
    if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must hold integer ids")
    arr = arr.astype(np.int64)
    if arr.size > 0 and (arr.min() < 0 or arr.max() >= vocab_size):
        raise ValueError(f"{name} must lie in [0, {vocab_size})")
    return arr


def as_counts(counts: object) -> np.ndarray:
    """A float64 2-D copy of a count matrix with finite, non-negative entries and a positive total."""
    m = np.array(counts, dtype=np.float64)
    if m.ndim != 2 or not np.isfinite(m).all() or (m < 0).any() or m.sum() <= 0:
        raise ValueError("counts must be a 2-D matrix of non-negative finite numbers with a positive total")
    return m


def log_sigmoid(x: np.ndarray) -> np.ndarray:
    """log(1 / (1 + exp(-x))) without overflow."""
    return -np.logaddexp(0.0, -x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)) without overflow or underflow warnings."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def cooccurrence_counts(tokens: object, vocab_size: int, window: int) -> np.ndarray:
    """(V, V) int64 matrix: counts[w, c] = number of position pairs (i, j) with 1 <= |i - j| <= window,
    tokens[i] = w and tokens[j] = c. Symmetric. ValueError if window < 1, tokens is not 1-D or an id is outside
    [0, V).
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    ids = as_ids("tokens", tokens, vocab_size)
    if ids.ndim != 1:
        raise ValueError("tokens must be 1-D")
    flat = np.zeros(vocab_size * vocab_size, dtype=np.int64)
    for offset in range(1, window + 1):
        left, right = ids[:-offset], ids[offset:]
        flat += np.bincount(left * vocab_size + right, minlength=vocab_size * vocab_size)
    counts = flat.reshape(vocab_size, vocab_size)
    return counts + counts.T


def ppmi(counts: object, alpha: float = 0.75) -> np.ndarray:
    """Positive PMI with context-distribution smoothing. With N = total, #w = row sums, #c = column sums:
    P(w, c) = counts / N, P(w) = #w / N, P_alpha(c) = #c**alpha / sum(#c'**alpha) and
    PPMI = max(log(P(w, c) / (P(w) P_alpha(c))), 0) (natural log), 0 wherever counts is 0. No warnings.
    ValueError for an invalid count matrix or alpha outside (0, 1].
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    m = as_counts(counts)
    total = m.sum()
    p_w = m.sum(axis=1, keepdims=True) / total
    col = m.sum(axis=0, keepdims=True) ** alpha
    p_c = col / col.sum()
    expected = p_w * p_c
    out = np.zeros_like(m)
    seen = m > 0
    out[seen] = np.log((m / total)[seen] / np.broadcast_to(expected, m.shape)[seen])
    return np.maximum(out, 0.0)


def svd_embeddings(matrix: object, dim: int, power: float = 0.5) -> np.ndarray:
    """Rows of U_k * S_k**power from the thin SVD of matrix (k = dim). Sign convention: each column of U_k is
    flipped so that its entry of largest absolute value is positive (on ties, the entry at the first index that
    np.argmax of the absolute values returns).
    ValueError if matrix is not 2-D finite or dim is outside [1, min(matrix.shape)].
    """
    m = np.array(matrix, dtype=np.float64)
    if m.ndim != 2 or not np.isfinite(m).all():
        raise ValueError("matrix must be 2-D and finite")
    if not 1 <= dim <= min(m.shape):
        raise ValueError(f"dim must lie in [1, {min(m.shape)}]")
    u, s, _ = np.linalg.svd(m, full_matrices=False)
    u = u[:, :dim]
    pivot = u[np.argmax(np.abs(u), axis=0), np.arange(dim)]
    u = u * np.where(pivot < 0, -1.0, 1.0)
    return u * s[:dim] ** power


def negative_sampling_probs(unigram_counts: object, power: float = 0.75) -> np.ndarray:
    """Noise distribution of word2vec: counts**power normalised to sum to 1. ValueError for a negative or
    non-finite count, an all-zero vector, or power < 0.
    """
    c = np.array(unigram_counts, dtype=np.float64)
    if c.ndim != 1 or not np.isfinite(c).all() or (c < 0).any() or c.sum() <= 0 or power < 0:
        raise ValueError("need a 1-D vector of non-negative counts with a positive total and power >= 0")
    weights = np.where(c > 0, c**power, 0.0)
    return weights / weights.sum()


def sgns_loss_and_grads(
    w: np.ndarray, c: np.ndarray, centers: object, contexts: object, negatives: object
) -> SGNSResult:
    """Sampled SGNS objective averaged over the B pairs:
    loss = -mean_b[log sigma(W[centers_b] . C[contexts_b]) + sum_k log sigma(-W[centers_b] . C[negatives_bk])],
    with W, C of shape (V, d), centers and contexts of shape (B,), negatives of shape (B, k). Gradients have the
    full (V, d) shapes, rows used several times accumulate (scatter-add). ValueError on shape or id errors.
    """
    w, c = np.array(w, dtype=np.float64), np.array(c, dtype=np.float64)
    if w.ndim != 2 or w.shape != c.shape:
        raise ValueError("W and C must be matrices of the same shape (V, d)")
    v = w.shape[0]
    ctr, ctx, neg = as_ids("centers", centers, v), as_ids("contexts", contexts, v), as_ids("negatives", negatives, v)
    if ctr.ndim != 1 or ctx.shape != ctr.shape or neg.ndim != 2 or neg.shape[0] != ctr.shape[0] or ctr.size == 0:
        raise ValueError("need centers (B,), contexts (B,), negatives (B, K) with B >= 1")
    batch = ctr.shape[0]
    wc = w[ctr]  # (B, d)
    pos = np.einsum("bd,bd->b", wc, c[ctx])
    negs = np.einsum("bd,bkd->bk", wc, c[neg])
    loss = -(log_sigmoid(pos).sum() + log_sigmoid(-negs).sum()) / batch
    g_pos = (sigmoid(pos) - 1.0) / batch  # d loss / d pos
    g_neg = sigmoid(negs) / batch  # d loss / d negs
    grad_wc = g_pos[:, None] * c[ctx] + np.einsum("bk,bkd->bd", g_neg, c[neg])
    grad_w = np.zeros_like(w)
    grad_c = np.zeros_like(c)
    np.add.at(grad_w, ctr, grad_wc)
    np.add.at(grad_c, ctx, g_pos[:, None] * wc)
    np.add.at(grad_c, neg, g_neg[:, :, None] * wc[:, None, :])
    return SGNSResult(float(loss), grad_w, grad_c)


def sgns_expected_loss_and_grads(w: np.ndarray, c: np.ndarray, pair_counts: object, k: int) -> SGNSResult:
    """Expected SGNS objective over a whole corpus summarised by pair_counts (V, V) = #(w, c), with k negatives
    drawn from the unigram context distribution P(c) = #c / N (#c column sums, N total):
    loss = -(1 / N) sum_{w,c} [#(w,c) log sigma(x_wc) + k #w P(c) log sigma(-x_wc)], x = W C^T, #w row sums.
    ValueError on shape errors, an invalid count matrix or k < 1.
    """
    w, c = np.array(w, dtype=np.float64), np.array(c, dtype=np.float64)
    m = as_counts(pair_counts)
    if w.ndim != 2 or w.shape != c.shape or m.shape != (w.shape[0], w.shape[0]):
        raise ValueError("need W, C of shape (V, d) and pair_counts of shape (V, V)")
    if k < 1:
        raise ValueError("k must be >= 1")
    total = m.sum()
    negative = k * np.outer(m.sum(axis=1), m.sum(axis=0) / total)
    x = w @ c.T
    loss = -(m * log_sigmoid(x) + negative * log_sigmoid(-x)).sum() / total
    g = ((sigmoid(x) - 1.0) * m + sigmoid(x) * negative) / total  # d loss / d x
    return SGNSResult(float(loss), g @ c, g.T @ w)


def analogy(embeddings: object, a: int, b: int, c: int, exclude_inputs: bool = True) -> int:
    """3CosAdd: "a is to b as c is to ?". With rows normalised to unit length (n_i), return the index x maximising
    n_x . (n_b - n_a + n_c); with exclude_inputs, a, b and c are not candidates. Ties pick the smallest index.
    ValueError for a zero row, ids outside [0, V) or fewer than 4 rows when excluding.
    """
    e = np.array(embeddings, dtype=np.float64)
    if e.ndim != 2 or not np.isfinite(e).all():
        raise ValueError("embeddings must be a finite 2-D matrix")
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("every embedding must be non-zero")
    ids = as_ids("query", [a, b, c], e.shape[0])
    if exclude_inputs and e.shape[0] < 4:
        raise ValueError("need at least 4 rows when the inputs are excluded")
    n = e / norms
    scores = n @ (n[ids[1]] - n[ids[0]] + n[ids[2]])
    if exclude_inputs:
        scores[ids] = -np.inf
    return int(np.argmax(scores))
