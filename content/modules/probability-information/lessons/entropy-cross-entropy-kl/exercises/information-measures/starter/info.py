"""Entropy, cross-entropy and KL divergence of discrete distributions (in nats, along the last axis)."""

from __future__ import annotations

import numpy as np


def _check_distribution(p: np.ndarray, name: str) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError(f"{name} must be non-negative and sum to 1 along the last axis")
    return p


def entropy(p: np.ndarray) -> np.ndarray:
    """H(p) = -Σ p log p, with 0 · log 0 = 0."""
    raise NotImplementedError


def cross_entropy(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """H(p, q) = -Σ p log q; inf where q puts zero mass on an outcome that p can produce."""
    raise NotImplementedError


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p ‖ q) = Σ p log(p / q) = H(p, q) - H(p); never negative, 0 only when p = q."""
    raise NotImplementedError


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Provided (module 2.6): log of softmax along the last axis; -inf logits give -inf, i.e. probability 0."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def kl_from_logits(logits_p: np.ndarray, logits_q: np.ndarray) -> np.ndarray:
    """KL(softmax(logits_p) ‖ softmax(logits_q)) computed in log space, stable for any logits.

    A -inf logit is a masked token: probability 0 under p costs nothing, under q (where p > 0) gives inf.
    """
    raise NotImplementedError


def perplexity(token_log_probs: np.ndarray) -> float:
    """exp of the mean negative log-probability per token (natural log)."""
    raise NotImplementedError


def bits_per_byte(total_nll_nats: float, n_bytes: int) -> float:
    """Total negative log-likelihood of a text in nats, divided by its size: bits per UTF-8 byte."""
    raise NotImplementedError
