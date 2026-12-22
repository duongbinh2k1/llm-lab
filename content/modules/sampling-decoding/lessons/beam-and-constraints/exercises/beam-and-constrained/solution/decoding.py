"""Beam search with a length penalty and exact stopping, token masks from a character automaton intersected with a
vocabulary of multi-character tokens, constrained decoding, and stop sequences that span token boundaries."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

NEG_INF = -np.inf
DEAD = -1  # token_table entry for a token that leads out of the automaton

NextLogprobs = Callable[[tuple[int, ...]], np.ndarray]  # full prefix (prompt + generated) -> log-probs (V,)
NextLogits = Callable[[tuple[int, ...]], np.ndarray]  # generated tokens -> logits (V,)


@dataclass(frozen=True)
class Hypothesis:
    tokens: tuple[int, ...]  # generated tokens, ending with eos_id when finished
    logprob: float  # sum of the log-probabilities of the generated tokens
    score: float  # logprob / len(tokens) ** length_penalty
    finished: bool  # True if the last token is eos_id, False if cut by max_new_tokens


@dataclass(frozen=True)
class Dfa:
    """A deterministic automaton over characters: transitions[(state, char)] is the next state; a missing key means
    the character is not allowed in that state. States are 0 .. n_states - 1."""

    n_states: int
    start: int
    accept: frozenset[int]
    transitions: Mapping[tuple[int, str], int]

    def step(self, state: int, text: str) -> int:
        """State after reading text from state, or DEAD."""
        for char in text:
            state = self.transitions.get((state, char), DEAD)
            if state == DEAD:
                return DEAD
        return state


@dataclass(frozen=True)
class Constrained:
    tokens: tuple[int, ...]  # generated tokens, ending with eos_id when finished
    text: str  # concatenated token strings, without the eos token
    finished: bool  # True if eos_id was generated


def _checked_logprobs(values: np.ndarray, vocab_size: int | None) -> np.ndarray:
    lp = np.array(values, dtype=np.float64)
    if lp.ndim != 1 or (vocab_size is not None and lp.size != vocab_size):
        raise ValueError(f"next_logprobs must return shape ({vocab_size},), got {lp.shape}")
    if np.isnan(lp).any() or (lp > 0).any():
        raise ValueError("log-probabilities must be <= 0 and not NaN")
    return lp


def _score(logprob: float, length: int, length_penalty: float) -> float:
    return logprob / length**length_penalty


def _best_possible(logprob: float, length: int, max_new_tokens: int, length_penalty: float) -> float:
    """Upper bound on the final score of a live hypothesis of this logprob and length (log-probs are <= 0)."""
    final_length = max_new_tokens if length_penalty > 0 else length + 1
    return _score(logprob, final_length, length_penalty)


def _expand(
    next_logprobs: NextLogprobs, prompt: tuple[int, ...], live: list[tuple[tuple[int, ...], float]]
) -> list[tuple[float, int, int]]:
    """All finite candidates (cumulative logprob, parent rank, token), best first; ties by parent rank, then token."""
    candidates: list[tuple[float, int, int]] = []
    vocab: int | None = None
    for rank, (tokens, logprob) in enumerate(live):
        lp = _checked_logprobs(next_logprobs(prompt + tokens), vocab)
        vocab = lp.size
        for token in np.flatnonzero(np.isfinite(lp)):
            candidates.append((logprob + float(lp[token]), rank, int(token)))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    return candidates


def beam_search(
    next_logprobs: NextLogprobs,
    prompt: Sequence[int],
    eos_id: int,
    beam_width: int,
    max_new_tokens: int,
    length_penalty: float = 1.0,
    early_stopping: bool = False,
) -> list[Hypothesis]:
    """Beam search over next_logprobs(prompt + generated), which returns log-probabilities (<= 0, -inf allowed).

    Each step expands every live hypothesis by every token with a finite log-prob and sorts the candidates by
    cumulative logprob (descending; ties by parent rank, then token id). At the last step (step == max_new_tokens)
    the first beam_width candidates all become final. Otherwise the candidates are walked in order: an eos candidate
    at position < beam_width becomes final, a later one is dropped; the first beam_width non-eos candidates are the
    new live hypotheses (rank = order). A final hypothesis has score logprob / len(tokens) ** length_penalty
    (len counts eos) and joins a pool that keeps the beam_width best scores (ties: the earlier one stays).

    After each step, stop if there are no live hypotheses, or if the pool is full and either early_stopping is True
    or no live hypothesis can beat the worst pooled score: the best live logprob divided by max_new_tokens **
    length_penalty if length_penalty > 0, else by (its length + 1) ** length_penalty, is <= that score.
    (This is Hugging Face's early_stopping="never", not its default heuristic False.)
    Returns the pool, best score first (ties in pool order). ValueError for beam_width < 1, max_new_tokens < 1, or
    next_logprobs returning a wrong shape, NaN or a positive value."""
    if beam_width < 1 or max_new_tokens < 1:
        raise ValueError("beam_width and max_new_tokens must be >= 1")
    prompt_t = tuple(int(t) for t in prompt)
    live: list[tuple[tuple[int, ...], float]] = [((), 0.0)]
    pool: list[Hypothesis] = []

    def add_final(tokens: tuple[int, ...], logprob: float) -> None:
        hyp = Hypothesis(tokens, logprob, _score(logprob, len(tokens), length_penalty), tokens[-1] == eos_id)
        pool.append(hyp)
        pool.sort(key=lambda h: -h.score)  # stable: an earlier hypothesis stays ahead of an equal one
        del pool[beam_width:]

    for step in range(1, max_new_tokens + 1):
        candidates = _expand(next_logprobs, prompt_t, live)
        new_live: list[tuple[tuple[int, ...], float]] = []
        for position, (logprob, rank, token) in enumerate(candidates):
            tokens = live[rank][0] + (token,)
            if step == max_new_tokens:
                if position >= beam_width:
                    break
                add_final(tokens, logprob)
            elif token == eos_id:
                if position < beam_width:
                    add_final(tokens, logprob)
            else:
                new_live.append((tokens, logprob))
                if len(new_live) == beam_width:
                    break
        live = new_live
        if not live:
            break
        if len(pool) == beam_width:
            if early_stopping:
                break
            best = _best_possible(live[0][1], len(live[0][0]), max_new_tokens, length_penalty)
            if best <= pool[-1].score:
                break
    return pool


def token_table(dfa: Dfa, vocab: Sequence[str], eos_id: int) -> np.ndarray:
    """int64 array (n_states, V): entry [s, t] is the state after reading vocab[t] from state s, or DEAD (-1). The eos
    column is all DEAD (eos is handled by allowed_mask). ValueError for an empty non-eos token or eos_id outside
    [0, V)."""
    if not 0 <= eos_id < len(vocab):
        raise ValueError(f"eos_id {eos_id} outside [0, {len(vocab)})")
    table = np.full((dfa.n_states, len(vocab)), DEAD, dtype=np.int64)
    for token, text in enumerate(vocab):
        if token == eos_id:
            continue
        if not text:
            raise ValueError(f"token {token} is the empty string")
        for state in range(dfa.n_states):
            table[state, token] = dfa.step(state, text)
    return table


def live_states(table: np.ndarray, dfa: Dfa) -> np.ndarray:
    """bool (n_states,): True for the states from which an accepting state can be reached by zero or more tokens
    (token transitions of table, not single characters)."""
    live = np.zeros(dfa.n_states, dtype=bool)
    live[list(dfa.accept)] = True
    changed = True
    while changed:
        nxt = table.clip(min=0)
        reaches = ((table != DEAD) & live[nxt]).any(axis=1)
        changed = bool((reaches & ~live).any())
        live |= reaches
    return live


def allowed_mask(table: np.ndarray, live: np.ndarray, dfa: Dfa, state: int, eos_id: int) -> np.ndarray:
    """bool (V,): tokens that lead from state to a live state, plus eos_id iff state is accepting."""
    row = table[state]
    mask = (row != DEAD) & live[row.clip(min=0)]
    mask[eos_id] = state in dfa.accept
    return mask


def constrained_decode(
    next_logits: NextLogits,
    dfa: Dfa,
    vocab: Sequence[str],
    eos_id: int,
    max_new_tokens: int,
    rng: np.random.Generator | None = None,
) -> Constrained:
    """Generate up to max_new_tokens tokens whose text stays inside the language of dfa. Build token_table and
    live_states once. At each step: z = next_logits(generated tokens), disallowed tokens (allowed_mask) set to -inf;
    rng None: the lowest index of max(z); otherwise p = softmax(z), cdf = cumsum(p), u = rng.random(), token =
    searchsorted(cdf, u * cdf[-1], side="right") capped at the last index with p > 0. Stop after eos_id.
    ValueError if the start state is not live or max_new_tokens < 1; RuntimeError if every allowed token has a -inf
    logit."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    table = token_table(dfa, vocab, eos_id)
    live = live_states(table, dfa)
    if not live[dfa.start]:
        raise ValueError("the automaton cannot reach an accepting state with this vocabulary")
    state, tokens, pieces = dfa.start, [], []
    for _ in range(max_new_tokens):
        z = np.array(next_logits(tuple(tokens)), dtype=np.float64)
        if z.shape != (len(vocab),):
            raise ValueError(f"next_logits must return shape ({len(vocab)},), got {z.shape}")
        z = np.where(allowed_mask(table, live, dfa, state, eos_id), z, NEG_INF)
        if not np.isfinite(z).any():
            raise RuntimeError("every allowed token has a -inf logit")
        token = _choose(z, rng)
        tokens.append(token)
        if token == eos_id:
            return Constrained(tuple(tokens), "".join(pieces), True)
        pieces.append(vocab[token])
        state = int(table[state, token])
    return Constrained(tuple(tokens), "".join(pieces), False)


def _choose(z: np.ndarray, rng: np.random.Generator | None) -> int:
    """rng None: the lowest index of max(z). Otherwise p = exp(z - max z) normalised, cdf = cumsum(p), token =
    searchsorted(cdf, rng.random() * cdf[-1], side="right"), capped at the last index with p > 0."""
    if rng is None:
        return int(np.argmax(z))
    probs = np.exp(z - z.max())
    cdf = np.cumsum(probs / probs.sum())
    token = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
    return min(token, int(np.flatnonzero(probs > 0)[-1]))


class StopMatcher:
    """Streams generated text and stops at the first stop string, even when it spans several tokens.

    push(piece) appends piece to the held-back text and returns the text that is safe to show. If a stop string now
    occurs in the held text, the one that ends earliest wins (ties: the one listed first); the text before its
    start is returned, matched is set to it and stopped becomes True. Otherwise everything is returned except the
    longest suffix that is a proper prefix of some stop string, which is held back. finish() returns the held text
    (and clears it) when generation ends without a stop. ValueError for an empty stop string; RuntimeError on push
    or finish after a stop."""

    def __init__(self, stops: Sequence[str]) -> None:
        if any(not s for s in stops):
            raise ValueError("stop strings must be non-empty")
        self._stops = tuple(stops)
        self._held = ""
        self.matched: str | None = None

    @property
    def stopped(self) -> bool:
        return self.matched is not None

    def push(self, piece: str) -> str:
        if self.stopped:
            raise RuntimeError("push after a stop string")
        text = self._held + piece
        best: tuple[int, int, str] | None = None  # (end, start, stop)
        for stop in self._stops:
            start = text.find(stop)
            if start != -1 and (best is None or start + len(stop) < best[0]):
                best = (start + len(stop), start, stop)
        if best is not None:
            self._held = ""
            self.matched = best[2]
            return text[: best[1]]
        keep = self._partial_suffix(text)
        self._held = text[len(text) - keep :]
        return text[: len(text) - keep]

    def finish(self) -> str:
        if self.stopped:
            raise RuntimeError("finish after a stop string")
        rest, self._held = self._held, ""
        return rest

    def _partial_suffix(self, text: str) -> int:
        """Length of the longest suffix of text that is a proper prefix of a stop string."""
        longest = 0
        for stop in self._stops:
            for length in range(min(len(stop) - 1, len(text)), longest, -1):
                if text.endswith(stop[:length]):
                    longest = length
                    break
        return longest
