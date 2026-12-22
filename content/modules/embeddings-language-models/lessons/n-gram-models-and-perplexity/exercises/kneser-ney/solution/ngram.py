"""Interpolated Kneser-Ney n-gram language model: n-gram and continuation counts, discount estimate, next-token
probabilities, held-out cross-entropy in bits per token, and choosing the order on validation data."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

Ngram = tuple[int, ...]
FALLBACK_DISCOUNT = 0.5  # used when a level has no n-gram seen exactly once or exactly twice


@dataclass(frozen=True)
class ContextRow:
    counts: dict[int, int]  # next token -> count (raw at the top level, continuation count below it)
    total: int  # sum of counts
    types: int  # number of distinct next tokens, N1+(h .)


@dataclass(frozen=True)
class KneserNeyModel:
    order: int
    vocab_size: int
    discounts: tuple[float, ...]  # discounts[j - 1] is the discount of level j (j-grams)
    levels: tuple[dict[Ngram, ContextRow], ...]  # levels[j - 1] maps a context of j - 1 tokens to its row


@dataclass(frozen=True)
class OrderChoice:
    order: int  # the order with the lowest validation cross-entropy (smallest order on ties)
    bits: tuple[float, ...]  # validation bits per token, one per candidate order, in the given order


def as_tokens(tokens: object, vocab_size: int | None = None) -> np.ndarray:
    """A 1-D int64 copy of tokens; with vocab_size, every id must lie in [0, vocab_size). ValueError otherwise."""
    arr = np.array(tokens)
    if arr.ndim != 1 or (arr.size > 0 and not np.issubdtype(arr.dtype, np.integer)):
        raise ValueError("tokens must be a 1-D sequence of integer ids")
    arr = arr.astype(np.int64)
    if vocab_size is not None:
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if arr.size > 0 and (arr.min() < 0 or arr.max() >= vocab_size):
            raise ValueError(f"token ids must lie in [0, {vocab_size})")
    return arr


def count_ngrams(tokens: object, n: int) -> dict[Ngram, int]:
    """Count every contiguous n-gram of tokens: {(t_i, ..., t_{i+n-1}): count}, keys are tuples of Python ints.
    Fewer than n tokens give an empty dict. ValueError if n < 1 or tokens is not a 1-D integer sequence.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    ids = as_tokens(tokens).tolist()
    return dict(Counter(tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)))


def continuation_counts(tokens: object, n: int) -> dict[Ngram, int]:
    """N1+(. g) for every n-gram g that has a left neighbour: the number of distinct tokens x such that the
    (n+1)-gram (x,) + g occurs in tokens. ValueError if n < 1.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    longer = count_ngrams(tokens, n + 1)
    return dict(Counter(gram[1:] for gram in longer))


def estimate_discount(count_values: Iterable[int]) -> float:
    """Ney et al. (1994): D = n1 / (n1 + 2 n2), with n1, n2 the number of values equal to 1 and to 2.
    FALLBACK_DISCOUNT when n1 or n2 is zero.
    """
    values = list(count_values)
    n1 = sum(1 for v in values if v == 1)
    n2 = sum(1 for v in values if v == 2)
    if n1 == 0 or n2 == 0:
        return FALLBACK_DISCOUNT
    return n1 / (n1 + 2 * n2)


def _rows(grams: dict[Ngram, int]) -> dict[Ngram, ContextRow]:
    grouped: dict[Ngram, dict[int, int]] = {}
    for gram, count in grams.items():
        grouped.setdefault(gram[:-1], {})[gram[-1]] = count
    return {h: ContextRow(nxt, sum(nxt.values()), len(nxt)) for h, nxt in grouped.items()}


def fit_kneser_ney(
    tokens: object, order: int, vocab_size: int, discounts: Sequence[float] | None = None
) -> KneserNeyModel:
    """Interpolated Kneser-Ney with one discount per level. Level `order` uses raw counts c(h w); every lower level
    j uses continuation counts N1+(. h w) of its j-grams. discounts=None estimates each level's discount from that
    level's count values with estimate_discount. ValueError if order < 1, a token id is outside [0, vocab_size),
    len(discounts) != order or a discount is outside (0, 1].
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    ids = as_tokens(tokens, vocab_size)
    grams = [continuation_counts(ids, j) if j < order else count_ngrams(ids, j) for j in range(1, order + 1)]
    if discounts is None:
        chosen = tuple(estimate_discount(g.values()) for g in grams)
    else:
        chosen = tuple(float(d) for d in discounts)
        if len(chosen) != order or any(not 0.0 < d <= 1.0 for d in chosen):
            raise ValueError("need one discount in (0, 1] per level")
    return KneserNeyModel(order, vocab_size, chosen, tuple(_rows(g) for g in grams))


def _context(model: KneserNeyModel, context: object) -> Ngram:
    ids = as_tokens(context, model.vocab_size).tolist()
    keep = min(len(ids), model.order - 1)
    return tuple(ids[len(ids) - keep :])


def prob(model: KneserNeyModel, context: object, token: int) -> float:
    """P(token | context). Only the last order - 1 tokens of context are used (all of them if it is shorter).
    Built bottom-up: P_0 = 1 / V; for j = 1 .. len(h) + 1 with h_j the last j - 1 context tokens and row = the
    level-j row of h_j, P_j = max(c - D_j, 0) / total + D_j * types / total * P_{j-1} if the row exists, else
    P_j = P_{j-1}. ValueError if token is not an integer (bool included) or token or a context id is
    outside [0, V).
    """
    if isinstance(token, bool) or not isinstance(token, (int, np.integer)) or not 0 <= token < model.vocab_size:
        raise ValueError(f"token must be an integer id in [0, {model.vocab_size})")
    h = _context(model, context)
    p = 1.0 / model.vocab_size
    for j in range(1, len(h) + 2):
        row = model.levels[j - 1].get(h[len(h) - (j - 1) :])
        if row is not None:
            d = model.discounts[j - 1]
            p = max(row.counts.get(int(token), 0) - d, 0.0) / row.total + d * row.types / row.total * p
    return p


def next_token_distribution(model: KneserNeyModel, context: object) -> np.ndarray:
    """The whole distribution P(. | context) as a float64 array of length V, by the same recursion as prob."""
    h = _context(model, context)
    p = np.full(model.vocab_size, 1.0 / model.vocab_size)
    for j in range(1, len(h) + 2):
        row = model.levels[j - 1].get(h[len(h) - (j - 1) :])
        if row is not None:
            d = model.discounts[j - 1]
            counts = np.zeros(model.vocab_size)
            counts[list(row.counts)] = list(row.counts.values())
            p = np.maximum(counts - d, 0.0) / row.total + d * row.types / row.total * p
    return p


def cross_entropy_bits(model: KneserNeyModel, tokens: object) -> float:
    """Mean of -log2 P(t_i | t_max(0, i-order+1) .. t_{i-1}) over every position i of tokens, the first one
    included (empty context). ValueError for an empty sequence or ids outside [0, V).
    """
    ids = as_tokens(tokens, model.vocab_size).tolist()
    if not ids:
        raise ValueError("need at least one token")
    span = model.order - 1
    total = sum(-math.log2(prob(model, ids[max(0, i - span) : i], ids[i])) for i in range(len(ids)))
    return total / len(ids)


def choose_order(train: object, valid: object, vocab_size: int, orders: Sequence[int]) -> OrderChoice:
    """Fit fit_kneser_ney(train, n, vocab_size) for each n in orders (estimated discounts) and keep the order with
    the lowest cross_entropy_bits on valid; the smallest order wins ties. ValueError for an empty orders list.
    """
    if len(orders) == 0:
        raise ValueError("need at least one candidate order")
    bits = tuple(cross_entropy_bits(fit_kneser_ney(train, n, vocab_size), valid) for n in orders)
    best = min(zip(bits, orders, strict=True))[1]
    return OrderChoice(best, bits)
