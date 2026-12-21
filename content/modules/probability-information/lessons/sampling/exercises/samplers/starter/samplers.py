"""Sampling from discrete distributions: inverse CDF, Gumbel-max, and the speculative-decoding acceptance rule."""

from __future__ import annotations

import numpy as np


def sample_categorical(probs: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """size independent draws from the categorical distribution probs, by inverting its CDF."""
    raise NotImplementedError


def gumbel_max(logits: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """size independent draws from softmax(logits) without computing the softmax: argmax(logits + Gumbel noise)."""
    raise NotImplementedError


def speculative_accept(
    p: np.ndarray, q: np.ndarray, drafts: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Turn draft tokens sampled from q into tokens distributed exactly as p.

    Each draft x is kept with probability min(1, p[x] / q[x]); a rejected draft is replaced by a draw from
    the residual max(0, p - q), normalized. Returns (tokens, accepted).
    """
    raise NotImplementedError
