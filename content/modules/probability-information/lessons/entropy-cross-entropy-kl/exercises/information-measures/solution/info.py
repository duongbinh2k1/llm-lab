"""Entropy, cross-entropy and KL divergence of discrete distributions (in nats, along the last axis)."""

from __future__ import annotations

import math

import numpy as np


def _check_distribution(p: np.ndarray, name: str) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6):
        raise ValueError(f"{name} must be non-negative and sum to 1 along the last axis")
    return p


def entropy(p: np.ndarray) -> np.ndarray:
    """H(p) = -Σ p log p, with 0 · log 0 = 0."""
    p = _check_distribution(p, "p")
    safe = np.where(p > 0, p, 1.0)  # log(1) = 0, so the 0 · log 0 terms vanish without a warning
    return -np.sum(p * np.log(safe), axis=-1)


def cross_entropy(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """H(p, q) = -Σ p log q; inf where q puts zero mass on an outcome that p can produce."""
    p, q = _check_distribution(p, "p"), _check_distribution(q, "q")
    support = p > 0
    impossible = np.any(support & (q == 0), axis=-1)
    terms = np.where(support, p * np.log(np.where(support & (q > 0), q, 1.0)), 0.0)
    return np.where(impossible, np.inf, -np.sum(terms, axis=-1))


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p ‖ q) = Σ p log(p / q) = H(p, q) - H(p); never negative, 0 only when p = q."""
    p, q = _check_distribution(p, "p"), _check_distribution(q, "q")
    support = p > 0
    impossible = np.any(support & (q == 0), axis=-1)
    both = support & (q > 0)
    # log p - log q rather than log(p / q): the ratio overflows when q is subnormal
    log_ratio = np.log(np.where(both, p, 1.0)) - np.log(np.where(both, q, 1.0))
    kl = np.maximum(np.sum(p * log_ratio, axis=-1), 0.0)  # rounding can leave -1e-16 when p ≈ q
    return np.where(impossible, np.inf, kl)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Provided (module 2.6): log of softmax along the last axis; -inf logits give -inf, i.e. probability 0."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def kl_from_logits(logits_p: np.ndarray, logits_q: np.ndarray) -> np.ndarray:
    """KL(softmax(logits_p) ‖ softmax(logits_q)) computed in log space, stable for any logits.

    A -inf logit is a masked token: probability 0 under p costs nothing, under q (where p > 0) gives inf.
    """
    logits_p, logits_q = np.asarray(logits_p, dtype=np.float64), np.asarray(logits_q, dtype=np.float64)
    if not (np.all(np.isfinite(logits_p).any(axis=-1)) and np.all(np.isfinite(logits_q).any(axis=-1))):
        raise ValueError("every row of logits needs at least one finite entry")
    log_p, log_q = log_softmax(logits_p), log_softmax(logits_q)
    p = np.exp(log_p)
    # only where p > 0: skips the -inf - (-inf) of a token masked in both
    diff = np.subtract(log_p, log_q, out=np.zeros_like(log_p), where=p > 0)
    return np.maximum(np.sum(p * diff, axis=-1), 0.0)  # rounding can leave -1e-17 when p ≈ q


def perplexity(token_log_probs: np.ndarray) -> float:
    """exp of the mean negative log-probability per token (natural log)."""
    lp = np.asarray(token_log_probs, dtype=np.float64)
    if lp.size == 0 or np.any(lp > 0):
        raise ValueError("need at least one log-probability, and log-probabilities are <= 0")
    return float(np.exp(-lp.mean()))


def bits_per_byte(total_nll_nats: float, n_bytes: int) -> float:
    """Total negative log-likelihood of a text in nats, divided by its size: bits per UTF-8 byte."""
    if n_bytes <= 0:
        raise ValueError("n_bytes must be positive")
    return total_nll_nats / math.log(2) / n_bytes
