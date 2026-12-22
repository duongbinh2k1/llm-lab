"""Logits processors and a sampler for one decoding step: logit bias, repetition, frequency and presence penalties,
temperature, top-k, top-p, min-p, then greedy or inverse-CDF sampling, with the log-probabilities before and after
processing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

NEG_INF = -np.inf


@dataclass(frozen=True)
class SamplingConfig:
    """Decoding parameters with the meaning they have in vLLM's SamplingParams. temperature 0 means greedy; top_k 0,
    top_p 1, min_p 0, repetition_penalty 1 and zero frequency/presence penalties switch the step off."""

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    logit_bias: Mapping[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (np.isfinite(self.temperature) and self.temperature >= 0):
            raise ValueError(f"temperature must be finite and >= 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if not 0 <= self.min_p <= 1:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")
        if not (np.isfinite(self.repetition_penalty) and self.repetition_penalty > 0):
            raise ValueError(f"repetition_penalty must be finite and > 0, got {self.repetition_penalty}")
        if not (np.isfinite(self.frequency_penalty) and np.isfinite(self.presence_penalty)):
            raise ValueError("frequency_penalty and presence_penalty must be finite")


@dataclass(frozen=True)
class Sample:
    token: int
    logprob: float  # log-probability of token under the processed distribution the token was chosen from
    raw_logprob: float  # log-probability of token under log_softmax of the raw logits


def _as_logits(logits: np.ndarray, *, one_dim: bool = False) -> np.ndarray:
    """A float64 copy of logits with shape (..., V), V >= 1. ValueError on NaN, +inf, a 0-d array, an empty last
    axis, a row without any finite logit, or (when one_dim) more than one dimension."""
    z = np.array(logits, dtype=np.float64)
    if z.ndim == 0 or z.shape[-1] == 0:
        raise ValueError(f"logits must have shape (..., V) with V >= 1, got {z.shape}")
    if one_dim and z.ndim != 1:
        raise ValueError(f"logits must be one-dimensional, got shape {z.shape}")
    if np.isnan(z).any() or np.isposinf(z).any():
        raise ValueError("logits must not contain NaN or +inf")
    if not np.isfinite(z).any(axis=-1).all():
        raise ValueError("every row of logits needs at least one finite value")
    return z


def _as_ids(ids: Sequence[int] | np.ndarray, vocab_size: int) -> np.ndarray:
    """Token ids as a 1-D int64 array; ValueError when one is outside [0, vocab_size)."""
    arr = np.asarray(ids, dtype=np.int64).reshape(-1)
    if arr.size and (arr.min() < 0 or arr.max() >= vocab_size):
        raise ValueError(f"token ids must be in [0, {vocab_size})")
    return arr


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """log softmax over the last axis with max subtraction; -inf entries stay -inf. Each row needs a finite entry."""
    z = np.asarray(logits, dtype=np.float64)
    m = np.max(z, axis=-1, keepdims=True)
    shifted = z - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def apply_logit_bias(logits: np.ndarray, bias: Mapping[int, float]) -> np.ndarray:
    """New 1-D array with bias[t] added to logit t. A bias of -inf bans the token. ValueError for a token id outside
    [0, V) or a NaN/+inf bias."""
    z = _as_logits(logits, one_dim=True)
    for token, value in bias.items():
        if not 0 <= int(token) < z.size:
            raise ValueError(f"logit_bias token {token} outside [0, {z.size})")
        if np.isnan(value) or np.isposinf(value):
            raise ValueError(f"logit_bias value for token {token} must not be NaN or +inf")
        z[int(token)] += value
    return z


def apply_repetition_penalty(logits: np.ndarray, context_ids: Sequence[int], penalty: float) -> np.ndarray:
    """CTRL repetition penalty (Keskar et al. 2019) as Hugging Face and vLLM apply it: every token that appears in
    context_ids at least once has its logit divided by penalty if it is > 0 and multiplied by penalty otherwise,
    once, however many times it appears. ValueError if penalty <= 0 or not finite, or an id is out of range."""
    z = _as_logits(logits, one_dim=True)
    if not (np.isfinite(penalty) and penalty > 0):
        raise ValueError(f"penalty must be finite and > 0, got {penalty}")
    seen = np.unique(_as_ids(context_ids, z.size))
    values = z[seen]
    z[seen] = np.where(values > 0, values / penalty, values * penalty)
    return z


def apply_frequency_presence(
    logits: np.ndarray, output_ids: Sequence[int], frequency: float, presence: float
) -> np.ndarray:
    """OpenAI-style penalties over the generated tokens only: z[t] -= frequency * count[t] + presence * (count[t] > 0).
    ValueError for a non-finite penalty or an id out of range."""
    z = _as_logits(logits, one_dim=True)
    if not (np.isfinite(frequency) and np.isfinite(presence)):
        raise ValueError("frequency and presence must be finite")
    counts = np.bincount(_as_ids(output_ids, z.size), minlength=z.size).astype(np.float64)
    return z - frequency * counts - presence * (counts > 0)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """logits / temperature over any shape (..., V). ValueError unless temperature is finite and > 0."""
    z = _as_logits(logits)
    if not (np.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    return z / temperature


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """Row-wise over (..., V): keep every logit >= the k-th largest logit of its row (so ties with the k-th are all
    kept) and set the others to -inf. k >= V keeps everything. ValueError if k < 1."""
    z = _as_logits(logits)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k >= z.shape[-1]:
        return z
    kth = np.partition(z, -k, axis=-1)[..., -k, None]
    return np.where(z >= kth, z, NEG_INF)


def top_p_filter(logits: np.ndarray, top_p: float) -> np.ndarray:
    """Nucleus filter, row-wise over (..., V): with p = softmax(row), keep token i iff the probability mass of the
    tokens whose logit is strictly greater than z[i] is < top_p; set the rest to -inf. Tokens with equal logits are
    kept or removed together, and the largest logit is always kept. top_p == 1 returns the logits unchanged.
    ValueError unless 0 < top_p <= 1."""
    z = _as_logits(logits)
    if not 0 < top_p <= 1:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    if top_p == 1:
        return z
    probs = np.exp(log_softmax(z))
    order = np.argsort(-z, axis=-1, kind="stable")
    z_sorted = np.take_along_axis(z, order, axis=-1)
    p_sorted = np.take_along_axis(probs, order, axis=-1)
    mass_before = np.cumsum(p_sorted, axis=-1) - p_sorted
    # inside a run of equal logits every token gets the mass before the first token of the run
    new_run = np.ones(z_sorted.shape, dtype=bool)
    new_run[..., 1:] = z_sorted[..., 1:] != z_sorted[..., :-1]
    run_start = np.maximum.accumulate(np.where(new_run, np.arange(z.shape[-1]), 0), axis=-1)
    mass_above = np.take_along_axis(mass_before, run_start, axis=-1)
    keep_sorted = mass_above < top_p
    keep = np.empty_like(keep_sorted)
    np.put_along_axis(keep, order, keep_sorted, axis=-1)
    return np.where(keep, z, NEG_INF)


def min_p_filter(logits: np.ndarray, min_p: float) -> np.ndarray:
    """Row-wise over (..., V): keep token i iff p_i >= min_p * max(p), computed as exp(z_i - max z) >= min_p, and
    set the rest to -inf. ValueError unless 0 <= min_p <= 1."""
    z = _as_logits(logits)
    if not 0 <= min_p <= 1:
        raise ValueError(f"min_p must be in [0, 1], got {min_p}")
    ratio = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return np.where(ratio >= min_p, z, NEG_INF)


def process_logits(
    logits: np.ndarray, config: SamplingConfig, prompt_ids: Sequence[int], output_ids: Sequence[int]
) -> np.ndarray:
    """The pipeline on one row of logits (V,), in this order: logit bias; repetition penalty over prompt_ids and
    output_ids; frequency and presence penalties over output_ids; then, unless temperature == 0 (greedy):
    temperature, top-k (if top_k > 0), top-p (if top_p < 1), min-p (if min_p > 0). A step whose parameter switches it
    off is skipped. ValueError if no finite logit is left after the penalties."""
    z = _as_logits(logits, one_dim=True)
    vocab_size = z.size
    prompt = _as_ids(prompt_ids, vocab_size)
    output = _as_ids(output_ids, vocab_size)
    if config.logit_bias:
        z = apply_logit_bias(z, config.logit_bias)
    if config.repetition_penalty != 1:
        z = apply_repetition_penalty(z, np.concatenate([prompt, output]), config.repetition_penalty)
    if config.frequency_penalty != 0 or config.presence_penalty != 0:
        z = apply_frequency_presence(z, output, config.frequency_penalty, config.presence_penalty)
    if not np.isfinite(z).any():
        raise ValueError("every token was removed by logit bias or penalties")
    if config.temperature == 0:
        return z
    z = apply_temperature(z, config.temperature)
    if config.top_k > 0:
        z = top_k_filter(z, config.top_k)
    if config.top_p < 1:
        z = top_p_filter(z, config.top_p)
    if config.min_p > 0:
        z = min_p_filter(z, config.min_p)
    return z


def sample_token(
    logits: np.ndarray,
    config: SamplingConfig,
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
    rng: np.random.Generator,
) -> Sample:
    """One decoding step. z = process_logits(...). Greedy (temperature 0): the lowest index of max(z), and rng is not
    used. Otherwise p = exp(log_softmax(z)), cdf = cumsum(p), u = rng.random() (exactly one draw), token =
    searchsorted(cdf, u * cdf[-1], side="right"), capped at the last index with p > 0. logprob is
    log_softmax(z)[token], raw_logprob is log_softmax(logits)[token]."""
    raw = _as_logits(logits, one_dim=True)
    z = process_logits(raw, config, prompt_ids, output_ids)
    logprobs = log_softmax(z)
    if config.temperature == 0:
        token = int(np.argmax(z))
    else:
        probs = np.exp(logprobs)
        cdf = np.cumsum(probs)
        u = rng.random()
        token = int(np.searchsorted(cdf, u * cdf[-1], side="right"))
        token = min(token, int(np.flatnonzero(probs > 0)[-1]))
    return Sample(token=token, logprob=float(logprobs[token]), raw_logprob=float(log_softmax(raw)[token]))
