"""Sampling from discrete distributions: inverse CDF, Gumbel-max, and the speculative-decoding acceptance rule."""

from __future__ import annotations

import numpy as np


def sample_categorical(probs: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """size independent draws from the categorical distribution probs, by inverting its CDF."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0 or np.any(probs < 0) or probs.sum() <= 0:
        raise ValueError("probs must be a non-empty 1-D array of non-negative weights with a positive sum")
    cdf = np.cumsum(probs)
    # u in [0, 1) times the total stays strictly below cdf[-1], whatever the rounding of the sum
    u = rng.random(size) * cdf[-1]
    # the first index whose cdf exceeds u: a zero-probability outcome repeats the previous cdf, so it never wins
    return np.searchsorted(cdf, u, side="right")


def gumbel_max(logits: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """size independent draws from softmax(logits) without computing the softmax: argmax(logits + Gumbel noise)."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0 or not np.any(np.isfinite(logits)):
        raise ValueError("logits must be a non-empty 1-D array with at least one finite entry")
    # u in [tiny, 1): -log(u) is in (0, 709], so neither log ever sees 0
    u = rng.uniform(np.finfo(np.float64).tiny, 1.0, size=(size, logits.size))
    gumbel = -np.log(-np.log(u))
    return np.argmax(logits + gumbel, axis=1)


def speculative_accept(
    p: np.ndarray, q: np.ndarray, drafts: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Turn draft tokens sampled from q into tokens distributed exactly as p.

    Each draft x is kept with probability min(1, p[x] / q[x]); a rejected draft is replaced by a draw from
    the residual max(0, p - q), normalized. Returns (tokens, accepted).
    """
    p, q = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    drafts = np.asarray(drafts)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("p and q must be 1-D arrays of the same length")
    if drafts.ndim != 1 or not np.issubdtype(drafts.dtype, np.integer) or np.any((drafts < 0) | (drafts >= p.size)):
        raise ValueError(f"drafts must be a 1-D array of token ids in [0, {p.size})")
    if np.any(q[drafts] <= 0):
        raise ValueError("a draft token must have positive probability under q")
    accept_prob = np.minimum(1.0, p[drafts] / q[drafts])
    accepted = rng.random(drafts.size) < accept_prob
    tokens = drafts.copy()
    n_rejected = int((~accepted).sum())
    if n_rejected:  # p == q leaves an all-zero residual, but then nothing is ever rejected
        tokens[~accepted] = sample_categorical(np.maximum(p - q, 0.0), rng, n_rejected)
    return tokens, accepted
