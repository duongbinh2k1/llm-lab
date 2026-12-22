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
    raise NotImplementedError


def ppmi(counts: object, alpha: float = 0.75) -> np.ndarray:
    """Positive PMI with context-distribution smoothing. With N = total, #w = row sums, #c = column sums:
    P(w, c) = counts / N, P(w) = #w / N, P_alpha(c) = #c**alpha / sum(#c'**alpha) and
    PPMI = max(log(P(w, c) / (P(w) P_alpha(c))), 0) (natural log), 0 wherever counts is 0. No warnings.
    ValueError for an invalid count matrix or alpha outside (0, 1].
    """
    raise NotImplementedError


def svd_embeddings(matrix: object, dim: int, power: float = 0.5) -> np.ndarray:
    """Rows of U_k * S_k**power from the thin SVD of matrix (k = dim). Sign convention: each column of U_k is
    flipped so that its entry of largest absolute value is positive (on ties, the entry at the first index that
    np.argmax of the absolute values returns).
    ValueError if matrix is not 2-D finite or dim is outside [1, min(matrix.shape)].
    """
    raise NotImplementedError


def negative_sampling_probs(unigram_counts: object, power: float = 0.75) -> np.ndarray:
    """Noise distribution of word2vec: counts**power normalised to sum to 1. ValueError for a negative or
    non-finite count, an all-zero vector, or power < 0.
    """
    raise NotImplementedError


def sgns_loss_and_grads(
    w: np.ndarray, c: np.ndarray, centers: object, contexts: object, negatives: object
) -> SGNSResult:
    """Sampled SGNS objective averaged over the B pairs:
    loss = -mean_b[log sigma(W[centers_b] . C[contexts_b]) + sum_k log sigma(-W[centers_b] . C[negatives_bk])],
    with W, C of shape (V, d), centers and contexts of shape (B,), negatives of shape (B, k). Gradients have the
    full (V, d) shapes, rows used several times accumulate (scatter-add). ValueError on shape or id errors.
    """
    raise NotImplementedError


def sgns_expected_loss_and_grads(w: np.ndarray, c: np.ndarray, pair_counts: object, k: int) -> SGNSResult:
    """Expected SGNS objective over a whole corpus summarised by pair_counts (V, V) = #(w, c), with k negatives
    drawn from the unigram context distribution P(c) = #c / N (#c column sums, N total):
    loss = -(1 / N) sum_{w,c} [#(w,c) log sigma(x_wc) + k #w P(c) log sigma(-x_wc)], x = W C^T, #w row sums.
    ValueError on shape errors, an invalid count matrix or k < 1.
    """
    raise NotImplementedError


def analogy(embeddings: object, a: int, b: int, c: int, exclude_inputs: bool = True) -> int:
    """3CosAdd: "a is to b as c is to ?". With rows normalised to unit length (n_i), return the index x maximising
    n_x . (n_b - n_a + n_c); with exclude_inputs, a, b and c are not candidates. Ties pick the smallest index.
    ValueError for a zero row, ids outside [0, V) or fewer than 4 rows when excluding.
    """
    raise NotImplementedError
