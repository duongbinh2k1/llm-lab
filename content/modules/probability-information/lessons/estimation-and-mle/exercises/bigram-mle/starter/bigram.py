"""Maximum-likelihood bigram language model with add-k smoothing, and its held-out negative log-likelihood."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def count_bigrams(tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    """(vocab_size, vocab_size) int64 matrix: entry [a, b] counts how often token b directly follows token a."""
    raise NotImplementedError


def fit_bigram(counts: np.ndarray, k: float = 0.0) -> np.ndarray:
    """Row-normalized (counts + k): the MLE for k = 0, add-k smoothing otherwise.

    A row with no observations and k = 0 carries no information and becomes uniform.
    """
    raise NotImplementedError


def nll_per_token(probs: np.ndarray, tokens: np.ndarray) -> float:
    """Mean of -log p(x_t | x_{t-1}) over t = 1..n-1, in nats; inf if any transition has probability 0."""
    raise NotImplementedError


def choose_smoothing(train: np.ndarray, valid: np.ndarray, vocab_size: int, candidates: Sequence[float]) -> float:
    """The k among candidates with the lowest validation NLL (the smallest such k on a tie)."""
    raise NotImplementedError
