"""Speculative decoding: a drafter proposes tokens, the target model checks them all in one forward pass, and both KV
caches roll back to the tokens that were kept. The output has the distribution of the target model alone."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from model import TinyLM, draw, generate_plain, token_distribution

SUM_TOLERANCE = 1e-6  # how far the sum of a distribution may be from 1


# ------------------------------------------------------------------ provided
@dataclass(frozen=True)
class Proposal:
    """Draft tokens; row i of probs, shape (len(tokens), vocab), is the distribution q that tokens[i] was drawn from."""

    tokens: list[int]
    probs: np.ndarray


@dataclass(frozen=True)
class Verdict:
    accepted: int  # how many draft tokens are kept, from the left
    next_token: int  # the token that follows them


@dataclass(frozen=True)
class SpeculativeRun:
    tokens: list[int]  # the new tokens only, without the prompt
    target_forwards: int
    drafted: int  # draft tokens proposed, summed over the steps
    accepted: int  # draft tokens kept by accept_drafts, summed over the steps


class Drafter(Protocol):
    """What generate_speculative needs from any source of drafts."""

    def propose(self, context: Sequence[int], num_draft: int, rng: np.random.Generator) -> Proposal:
        """At most num_draft tokens that may follow context."""

    def rollback(self, length: int) -> None:
        """Forget everything after the first `length` tokens of the text."""


def _check_distributions(target_probs: np.ndarray, draft_probs: np.ndarray, num_drafts: int) -> None:
    if target_probs.ndim != 2 or draft_probs.shape != (num_drafts, target_probs.shape[1]):
        raise ValueError("draft_probs must be (K, vocab) for K drafts")
    if target_probs.shape[0] != num_drafts + 1:
        raise ValueError("target_probs must have one row per draft and one more")
    for probs in (target_probs, draft_probs):
        if (probs < 0).any() or (np.abs(probs.sum(axis=1) - 1) > SUM_TOLERANCE).any():
            raise ValueError("every row must be a probability distribution")


class LookupDrafter:
    """Drafts copied from the text itself by prompt_lookup: no model, no cache, and q puts all its mass on the draft."""

    def __init__(self, vocab_size: int, max_ngram: int) -> None:
        self.vocab_size = vocab_size
        self.max_ngram = max_ngram

    def propose(self, context: Sequence[int], num_draft: int, rng: np.random.Generator) -> Proposal:
        tokens = prompt_lookup(context, self.max_ngram, num_draft)
        return Proposal(tokens, np.eye(self.vocab_size)[np.array(tokens, dtype=np.int64)])

    def rollback(self, length: int) -> None:
        """Nothing to forget."""


# ------------------------------------------------------------------ to implement
def residual(target_row: np.ndarray, draft_row: np.ndarray) -> np.ndarray:
    """The distribution of the replacement for a rejected draft: max(0, p - q), normalised to sum 1. When p nowhere
    exceeds q (only rounding can cause this after a rejection), a copy of p."""
    left = np.maximum(target_row - draft_row, 0.0)
    total = left.sum()
    return np.asarray(left / total) if total > 0 else np.array(target_row)


def accept_drafts(
    target_probs: np.ndarray, draft_probs: np.ndarray, drafts: Sequence[int], rng: np.random.Generator
) -> Verdict:
    """The rule of section 2.3 lesson 4, applied from left to right. Row i of both arrays is the distribution at the
    position of drafts[i]; target_probs has one row more, for the position after the last draft.

    Draft x at row i is kept with probability min(1, p_i(x) / q_i(x)). At the first rejection, next_token is drawn from
    residual(p_i, q_i) and the later drafts are dropped. When all are kept, next_token is drawn from the last row of
    target_probs. ValueError on wrong shapes, on rows that are not distributions, and on any draft with
    q_i(x) = 0, also after the first rejection.
    """
    _check_distributions(target_probs, draft_probs, len(drafts))
    if any(draft_probs[i, token] <= 0 for i, token in enumerate(drafts)):
        raise ValueError("a draft token has probability 0 under the draft distribution")
    for i, token in enumerate(drafts):
        if rng.random() * draft_probs[i, token] >= target_probs[i, token]:
            return Verdict(i, draw(residual(target_probs[i], draft_probs[i]), rng))
    return Verdict(len(drafts), draw(target_probs[-1], rng))


def prompt_lookup(context: Sequence[int], max_ngram: int, num_draft: int) -> list[int]:
    """Drafts copied from the context. For n = max_ngram, max_ngram - 1, ..., 1: look for the last n tokens of the
    context at an earlier place, that is, starting before position len(context) - n (it may overlap the suffix); take
    the latest such place and return the tokens that follow it, at most num_draft of them. [] when no n matches.
    ValueError when max_ngram < 1 or num_draft < 0.
    """
    if max_ngram < 1 or num_draft < 0:
        raise ValueError("need max_ngram >= 1 and num_draft >= 0")
    tokens = list(context)
    for n in range(min(max_ngram, len(tokens) - 1), 0, -1):
        suffix = tokens[-n:]
        for start in range(len(tokens) - n - 1, -1, -1):
            if tokens[start : start + n] == suffix:
                return tokens[start + n : start + n + num_draft]
    return []


class ModelDrafter:
    """Drafts sampled from a small model with its own KV cache. One drafter serves one generation."""

    def __init__(self, model: TinyLM, temperature: float) -> None:
        self.model = model
        self.temperature = temperature
        self.cache = model.new_cache()

    def propose(self, context: Sequence[int], num_draft: int, rng: np.random.Generator) -> Proposal:
        """Draw num_draft tokens one after the other, with exactly one forward each. The first forward reads every token
        of context that is not in the cache yet (all of it on the first call, two tokens after a step that kept every
        draft); each later one reads the draft just drawn. The last draft is not read. The cache holds a prefix of
        context when propose is called. num_draft = 0 runs no forward and gives probs of shape (0, vocab_size)."""
        tokens: list[int] = []
        rows: list[np.ndarray] = []
        unread = list(context[self.cache.length :])
        for _ in range(num_draft):
            logits = self.model.forward(unread, self.cache)
            rows.append(token_distribution(logits[-1], self.temperature))
            tokens.append(draw(rows[-1], rng))
            unread = tokens[-1:]
        return Proposal(tokens, np.array(rows).reshape(len(tokens), self.model.vocab_size))

    def rollback(self, length: int) -> None:
        """Keep at most the first `length` tokens; a cache that is already shorter stays as it is."""
        self.cache.truncate(min(length, self.cache.length))


def generate_speculative(
    target: TinyLM,
    drafter: Drafter,
    prompt: Sequence[int],
    max_new_tokens: int,
    num_draft: int,
    temperature: float,
    rng: np.random.Generator,
    eos_id: int | None = None,
) -> SpeculativeRun:
    """Generate up to max_new_tokens tokens after prompt. One step, with `context` = prompt + the new tokens so far:

    1. ask the drafter for min(num_draft, tokens still missing - 1) drafts, so that a step never overshoots;
    2. one target forward over the context tokens that are not cached, followed by the drafts (the first step reads the
       whole prompt); its last len(drafts) + 1 rows, through token_distribution, are target_probs;
    3. accept_drafts, then add the kept drafts and next_token to the context;
    4. roll the target cache and the drafter back to len(context) - 1 tokens: the newest token has not been read.

    The drafter may return fewer drafts than asked, even none. With eos_id, the output ends with the first eos_id
    produced, also when it is an accepted draft in the middle of a step; the counts of that step are kept whole.
    ValueError when the prompt is empty, max_new_tokens < 1, num_draft < 0, or prompt plus max_new_tokens exceeds
    target.max_len.
    """
    if len(prompt) == 0 or max_new_tokens < 1 or num_draft < 0:
        raise ValueError("need a prompt, max_new_tokens >= 1 and num_draft >= 0")
    goal = len(prompt) + max_new_tokens
    if goal > target.max_len:
        raise ValueError(f"{goal} tokens do not fit in max_len {target.max_len}")
    context = list(prompt)
    cache = target.new_cache()
    forwards = drafted = accepted = 0
    while len(context) < goal:
        proposal = drafter.propose(context, min(num_draft, goal - len(context) - 1), rng)
        logits = target.forward(context[cache.length :] + proposal.tokens, cache)
        target_probs = token_distribution(logits[-(len(proposal.tokens) + 1) :], temperature)
        verdict = accept_drafts(target_probs, proposal.probs, proposal.tokens, rng)
        new_tokens = proposal.tokens[: verdict.accepted] + [verdict.next_token]
        forwards += 1
        drafted += len(proposal.tokens)
        accepted += verdict.accepted
        if eos_id is not None and eos_id in new_tokens:
            context += new_tokens[: new_tokens.index(eos_id) + 1]
            break
        context += new_tokens
        cache.truncate(len(context) - 1)
        drafter.rollback(len(context) - 1)
    return SpeculativeRun(context[len(prompt) :], forwards, drafted, accepted)


def expected_tokens(accept_prob: float, num_draft: int) -> float:
    """Y: the mean number of tokens per step when every draft is kept independently with probability accept_prob, the
    replacement or bonus token included: 1 + a + ... + a^K. ValueError when accept_prob is outside [0, 1] or
    num_draft < 0."""
    if not 0 <= accept_prob <= 1 or num_draft < 0:
        raise ValueError("need 0 <= accept_prob <= 1 and num_draft >= 0")
    return float(sum(accept_prob**i for i in range(num_draft + 1)))


def best_draft_length(accept_prob: float, draft_step_s: float, verify_s: Callable[[int], float], max_draft: int) -> int:
    """The K in 0..max_draft with the most tokens per second, expected_tokens(a, K) / (K * draft_step_s + verify_s(K)).
    verify_s(K) is the time of a target step that checks K drafts: K = 0 is plain decoding. The smallest K wins a tie.
    Nothing is assumed about the shape of verify_s: compare every K. ValueError when max_draft < 0, draft_step_s < 0, or
    verify_s(K) is not positive for some K.
    """
    if max_draft < 0 or draft_step_s < 0:
        raise ValueError("need max_draft >= 0 and draft_step_s >= 0")
    best_k, best_rate = 0, 0.0
    for k in range(max_draft + 1):
        verify = verify_s(k)
        if not verify > 0:
            raise ValueError("a target step must take a positive time")
        rate = expected_tokens(accept_prob, k) / (k * draft_step_s + verify)
        if rate > best_rate:
            best_k, best_rate = k, rate
    return best_k


if __name__ == "__main__":
    target = TinyLM(vocab_size=32, d_model=24, max_len=256, seed=0)
    draft = TinyLM(vocab_size=32, d_model=24, max_len=256, seed=1, blend_with=target, blend=0.8)
    prompt = [3, 1, 4, 1, 5]
    plain = generate_plain(target, prompt, 60, 0.0, np.random.default_rng(0))
    for k in (0, 1, 2, 4, 8):
        run = generate_speculative(target, ModelDrafter(draft, 0.0), prompt, 60, k, 0.0, np.random.default_rng(0))
        rate = run.accepted / max(run.drafted, 1)
        print(f"K={k}: same text {run.tokens == plain}, {run.target_forwards} target forwards, accepted {rate:.0%}")
