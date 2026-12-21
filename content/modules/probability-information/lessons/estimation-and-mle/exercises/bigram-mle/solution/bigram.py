"""Maximum-likelihood bigram language model with add-k smoothing, and its held-out negative log-likelihood."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def count_bigrams(tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    """(vocab_size, vocab_size) int64 matrix: entry [a, b] counts how often token b directly follows token a."""
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f"tokens must be a 1-D integer array, got shape {tokens.shape} and dtype {tokens.dtype}")
    if tokens.size and (tokens.min() < 0 or tokens.max() >= vocab_size):
        raise ValueError(f"token ids must be in [0, {vocab_size})")
    ids = tokens.astype(np.int64)  # int64 before multiplying: no overflow, and uint64 + int64 would become float
    pair_ids = ids[:-1] * vocab_size + ids[1:]  # one integer per (previous, next) pair
    counts = np.bincount(pair_ids, minlength=vocab_size * vocab_size)
    return counts.astype(np.int64, copy=False).reshape(vocab_size, vocab_size)


def fit_bigram(counts: np.ndarray, k: float = 0.0) -> np.ndarray:
    """Row-normalized (counts + k): the MLE for k = 0, add-k smoothing otherwise.

    A row with no observations and k = 0 carries no information and becomes uniform.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    smoothed = counts.astype(np.float64) + k
    totals = smoothed.sum(axis=1, keepdims=True)
    uniform = np.full_like(smoothed, 1.0 / smoothed.shape[1])
    return np.divide(smoothed, totals, out=uniform, where=totals > 0)


def nll_per_token(probs: np.ndarray, tokens: np.ndarray) -> float:
    """Mean of -log p(x_t | x_{t-1}) over t = 1..n-1, in nats; inf if any transition has probability 0."""
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or tokens.size < 2 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("need a 1-D integer array of at least two tokens to score one transition")
    if tokens.min() < 0 or tokens.max() >= probs.shape[0]:
        raise ValueError(f"token ids must be in [0, {probs.shape[0]})")
    p = probs[tokens[:-1], tokens[1:]]
    if np.any(p == 0.0):
        return float("inf")
    return float(-np.log(p).mean())


def choose_smoothing(train: np.ndarray, valid: np.ndarray, vocab_size: int, candidates: Sequence[float]) -> float:
    """The k among candidates with the lowest validation NLL (the smallest such k on a tie)."""
    counts = count_bigrams(train, vocab_size)  # count once, reuse for every k
    scores = [(nll_per_token(fit_bigram(counts, k), valid), k) for k in candidates]
    return min(scores)[1]
