"""Hidden tests: the acceptance rule, prompt lookup, the drafter, the whole loop, and the cost functions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from itertools import product

import numpy as np
import pytest
from model import KVCache, TinyLM, generate_plain, token_distribution
from scipy.stats import chi2
from speculative import (
    LookupDrafter,
    ModelDrafter,
    Proposal,
    accept_drafts,
    best_draft_length,
    expected_tokens,
    generate_speculative,
    prompt_lookup,
    residual,
)

P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.2, 0.3, 0.5])
SMALLEST_P_VALUE = 1e-6  # the seeds are fixed, so a correct solution that draws in another order gets one try


class RecordingLM(TinyLM):
    """A TinyLM that writes down which tokens every forward read, and at which position they started."""

    calls: list[tuple[int, list[int]]]

    def forward(self, tokens: Sequence[int], cache: KVCache) -> np.ndarray:
        if not hasattr(self, "calls"):
            self.calls = []
        self.calls.append((cache.length, list(tokens)))
        return super().forward(tokens, cache)


class ScriptedDrafter:
    """Proposes fixed tokens with q = 1, whatever the context, and records what it is asked."""

    def __init__(self, vocab_size: int, script: Callable[[int], list[int]]) -> None:
        self.vocab_size = vocab_size
        self.script = script
        self.asked: list[int] = []
        self.rollbacks: list[int] = []

    def propose(self, context: Sequence[int], num_draft: int, rng: np.random.Generator) -> Proposal:
        self.asked.append(num_draft)
        tokens = self.script(len(context))[:num_draft]
        return Proposal(tokens, np.eye(self.vocab_size)[np.array(tokens, dtype=np.int64)])

    def rollback(self, length: int) -> None:
        self.rollbacks.append(length)


def pair(blend: float, vocab: int = 16, seed: int = 0) -> tuple[RecordingLM, RecordingLM]:
    target = RecordingLM(vocab, 24, 128, seed)
    return target, RecordingLM(vocab, 24, 128, seed + 1000, blend_with=target, blend=blend)


def assert_follows(counts: np.ndarray, probs: np.ndarray, what: str) -> None:
    """Chi-square test of observed counts against exact probabilities; impossible outcomes must not occur."""
    possible = probs > 0
    assert counts[~possible].sum() == 0, f"{what}: an outcome of probability 0 was produced"
    expected = counts.sum() * probs[possible]
    statistic = ((counts[possible] - expected) ** 2 / expected).sum()
    p_value = chi2.sf(statistic, possible.sum() - 1)
    assert p_value > SMALLEST_P_VALUE, f"{what}: wrong distribution (p-value {p_value:.1e}), counts {counts}"


# ------------------------------------------------------------------ residual
def test_residual_of_the_lesson_example():
    np.testing.assert_allclose(residual(P, Q), [1.0, 0.0, 0.0])


def test_residual_is_normalised():
    out = residual(np.array([0.5, 0.4, 0.1]), np.array([0.2, 0.2, 0.6]))
    np.testing.assert_allclose(out, [0.6, 0.4, 0.0])


def test_residual_falls_back_to_p_when_nothing_is_left():
    np.testing.assert_allclose(residual(P, P), P)


def test_residual_does_not_modify_or_share_its_inputs():
    p, q = P.copy(), Q.copy()
    residual(p, q)
    out = residual(p, p)
    out[0] = 9.0
    np.testing.assert_array_equal(p, P)
    np.testing.assert_array_equal(q, Q)


# ------------------------------------------------------------------ accept_drafts
def rows(*tokens: int, vocab: int = 4) -> np.ndarray:
    return np.eye(vocab)[list(tokens)]


def test_all_drafts_kept_gives_the_bonus_token():
    verdict = accept_drafts(rows(1, 2, 3), rows(1, 2), [1, 2], np.random.default_rng(0))
    assert (verdict.accepted, verdict.next_token) == (2, 3)


@pytest.mark.parametrize("wrong_at", [0, 1, 2])
def test_stops_at_the_first_rejection(wrong_at: int):
    # The target wants 1, 1, 1 and the draft is wrong at one place only: later drafts that would match are dropped.
    drafts = [1, 1, 1]
    drafts[wrong_at] = 2
    verdict = accept_drafts(rows(1, 1, 1, 3), rows(*drafts), drafts, np.random.default_rng(0))
    assert (verdict.accepted, verdict.next_token) == (wrong_at, 1), "the replacement comes from the rejected position"


def test_no_draft_samples_from_the_target():
    verdict = accept_drafts(rows(2), np.zeros((0, 4)), [], np.random.default_rng(0))
    assert (verdict.accepted, verdict.next_token) == (0, 2)


def test_acceptance_rate_and_first_token_distribution():
    rng = np.random.default_rng(1)
    target_probs, draft_probs = np.array([P, [0.1, 0.1, 0.8]]), Q[None]
    first, kept, bonus = Counter(), 0, Counter()
    trials = 20_000
    for _ in range(trials):
        draft = int(rng.choice(3, p=Q))
        verdict = accept_drafts(target_probs, draft_probs, [draft], rng)
        first[draft if verdict.accepted else verdict.next_token] += 1
        kept += verdict.accepted
        if verdict.accepted:
            bonus[verdict.next_token] += 1
    assert abs(kept / trials - 0.7) < 0.02, f"min(p, q) sums to 0.7, got acceptance {kept / trials:.3f}"
    assert_follows(np.array([first[i] for i in range(3)]), P, "first token")
    assert_follows(np.array([bonus[i] for i in range(3)]), target_probs[1], "bonus token")


def test_a_draft_the_target_forbids_is_never_kept():
    rng = np.random.default_rng(2)
    for _ in range(300):
        verdict = accept_drafts(np.array([[0.0, 1.0], [0.5, 0.5]]), np.array([[0.5, 0.5]]), [0], rng)
        assert (verdict.accepted, verdict.next_token) == (0, 1)


@pytest.mark.parametrize(
    ("target_probs", "draft_probs", "drafts"),
    [
        (rows(1, 2), rows(1, 2), [1, 2]),  # no row for the bonus token
        (rows(1, 2, 3), rows(1), [1, 2]),  # one q row missing
        (rows(1, 2), rows(1, vocab=5), [1]),  # another vocabulary
        (2 * rows(1, 2), rows(1), [1]),  # p does not sum to 1
        (rows(1, 2), 0.5 * rows(1), [1]),  # q does not sum to 1
        (np.array([[1.5, -0.5], [1.0, 0.0]]), np.array([[1.0, 0.0]]), [0]),  # negative
        (rows(1, 2), rows(1), [3]),  # q gives the draft probability 0
        (rows(1, 1, 1), rows(2, 2), [2, 3]),  # the same for a draft after the first rejection
    ],
)
def test_accept_drafts_rejects_bad_input(target_probs: np.ndarray, draft_probs: np.ndarray, drafts: list[int]):
    with pytest.raises(ValueError):
        accept_drafts(target_probs, draft_probs, drafts, np.random.default_rng(0))


# ------------------------------------------------------------------ prompt_lookup
@pytest.mark.parametrize(
    ("context", "max_ngram", "num_draft", "expected"),
    [
        ([1, 2, 3, 4, 1, 2], 2, 2, [3, 4]),
        ([1, 2, 3, 4, 1, 2], 2, 10, [3, 4, 1, 2]),  # the copy may run to the end of the context
        ([1, 2, 3, 9, 2, 4, 1, 2], 2, 1, [3]),  # the longer n-gram wins over a later match of the shorter one
        ([5, 2, 7, 2, 8, 2], 3, 2, [8, 2]),  # latest earlier place
        ([1, 2, 1, 3, 9, 1], 1, 2, [3, 9]),
        ([7, 7, 7], 2, 4, [7]),  # the earlier place overlaps the suffix
        ([1, 2, 3], 2, 4, []),
        ([4], 3, 4, []),
        ([1, 2, 1], 1, 0, []),
    ],
)
def test_prompt_lookup(context: list[int], max_ngram: int, num_draft: int, expected: list[int]):
    before = list(context)
    assert prompt_lookup(context, max_ngram, num_draft) == expected
    assert context == before


def test_prompt_lookup_against_a_direct_search():
    rng = np.random.default_rng(3)
    for _ in range(300):
        context = rng.integers(0, 4, rng.integers(1, 30)).tolist()
        length, expected = len(context), []
        for n in (3, 2, 1):
            places = [s for s in range(length - n) if context[s : s + n] == context[length - n :]]
            if n < length and places:
                expected = context[places[-1] + n :][:5]
                break
        assert prompt_lookup(context, 3, 5) == expected, f"context {context}"


@pytest.mark.parametrize(("max_ngram", "num_draft"), [(0, 3), (2, -1)])
def test_prompt_lookup_rejects_bad_arguments(max_ngram: int, num_draft: int):
    with pytest.raises(ValueError):
        prompt_lookup([1, 2, 1], max_ngram, num_draft)


# ------------------------------------------------------------------ ModelDrafter
def test_drafter_reads_each_token_once():
    _, draft = pair(0.5)
    drafter = ModelDrafter(draft, 0.0)
    first = drafter.propose([3, 1, 4], 3, np.random.default_rng(0))
    assert draft.calls == [(0, [3, 1, 4]), (3, first.tokens[:1]), (4, first.tokens[1:2])]
    # Everything was kept: the drafter still has to read its own last draft, then the bonus token.
    context = [3, 1, 4, *first.tokens, 9]
    drafter.rollback(len(context) - 1)
    draft.calls.clear()
    drafter.propose(context, 1, np.random.default_rng(0))
    assert draft.calls == [(5, [first.tokens[2], 9])], "after a step that kept all drafts, two tokens are unread"


def test_drafter_rolls_back_rejected_drafts():
    _, draft = pair(0.5)
    drafter = ModelDrafter(draft, 0.0)
    drafter.propose([3, 1, 4], 4, np.random.default_rng(0))
    drafter.rollback(3)
    draft.calls.clear()
    again = drafter.propose([3, 1, 4, 8], 1, np.random.default_rng(0))
    assert draft.calls == [(3, [8])]
    fresh = ModelDrafter(draft, 0.0).propose([3, 1, 4, 8], 1, np.random.default_rng(0))
    np.testing.assert_allclose(again.probs, fresh.probs, atol=1e-12)


def test_drafter_rows_are_the_model_distributions():
    _, draft = pair(0.5)
    out = ModelDrafter(draft, 0.7).propose([3, 1], 4, np.random.default_rng(5))
    logits = draft.forward([3, 1, *out.tokens], draft.new_cache())
    np.testing.assert_allclose(out.probs, token_distribution(logits[1:5], 0.7), atol=1e-12)


def test_drafter_samples_from_its_rows():
    model = TinyLM(4, 8, 16, 7)
    rng = np.random.default_rng(6)
    probs = token_distribution(model.forward([1, 2], model.new_cache())[-1], 1.0)
    counts = np.zeros(4)
    for _ in range(4000):
        counts[ModelDrafter(model, 1.0).propose([1, 2], 1, rng).tokens[0]] += 1
    assert_follows(counts, probs, "drafts")


def test_drafter_with_zero_drafts_runs_nothing():
    _, draft = pair(0.5)
    out = ModelDrafter(draft, 1.0).propose([3, 1, 4], 0, np.random.default_rng(0))
    assert out.tokens == [] and out.probs.shape == (0, 16)
    assert not hasattr(draft, "calls")


# ------------------------------------------------------------------ generate_speculative
@pytest.mark.parametrize("num_draft", [0, 1, 2, 3, 5, 8])
@pytest.mark.parametrize("blend", [0.0, 0.7, 0.95])
def test_greedy_output_equals_plain_decoding(num_draft: int, blend: float):
    for seed in range(3):
        target, draft = pair(blend, seed=seed)
        prompt = np.random.default_rng(seed).integers(0, 16, 1 + 3 * seed).tolist()
        expected = generate_plain(target, prompt, 40, 0.0, np.random.default_rng(0))
        for drafter in (ModelDrafter(draft, 0.0), ModelDrafter(draft, 1.0), LookupDrafter(16, 3)):
            run = generate_speculative(target, drafter, prompt, 40, num_draft, 0.0, np.random.default_rng(seed))
            assert run.tokens == expected, f"K={num_draft}, seed {seed}, {type(drafter).__name__}"


@pytest.mark.parametrize("draft_temperature", [0.0, 1.0])
def test_sampled_text_has_the_target_distribution(draft_temperature: float):
    """Every text of 3 tokens over 3 symbols: exact probability under the target alone against 4 000 runs."""
    target = TinyLM(3, 8, 16, 1)
    draft = TinyLM(3, 8, 16, 2, blend_with=target, blend=0.4)
    texts = list(product(range(3), repeat=3))
    exact = []
    for text in texts:
        probs = token_distribution(target.forward([0, 1, *text], target.new_cache()), 1.0)
        exact.append(np.prod([probs[1 + i, token] for i, token in enumerate(text)]))
    rng = np.random.default_rng(20)
    counts = Counter()
    for _ in range(4000):
        drafter = ModelDrafter(draft, draft_temperature)
        counts[tuple(generate_speculative(target, drafter, [0, 1], 3, 2, 1.0, rng).tokens)] += 1
    assert_follows(np.array([counts[t] for t in texts]), np.array(exact), "texts of 3 tokens")


def test_identical_models_keep_every_draft():
    target, _ = pair(0.0)
    run = generate_speculative(target, ModelDrafter(target, 1.0), [5], 30, 4, 1.0, np.random.default_rng(0))
    # 30 tokens, 5 per step.
    assert (run.target_forwards, run.drafted, run.accepted) == (6, 24, 24)


def test_every_target_forward_reads_only_what_is_new():
    target, draft = pair(0.9)
    prompt = [3, 1, 4, 1, 5]
    run = generate_speculative(target, ModelDrafter(draft, 0.0), prompt, 40, 4, 0.0, np.random.default_rng(0))
    text = prompt + run.tokens
    assert 0 < run.accepted < run.drafted, "the test needs both kept and rejected drafts"
    assert len(target.calls) == run.target_forwards
    assert target.calls[0][0] == 0 and target.calls[0][1][:5] == prompt, (
        "the first step reads the prompt and the drafts"
    )
    assert len(target.calls[0][1]) == 9
    for start, tokens in target.calls[1:]:
        assert tokens[0] == text[start], "a step starts with the newest token, the only one not in the cache"
        assert len(tokens) <= 5
    assert sum(len(tokens) - 1 for _, tokens in target.calls[1:]) + 4 == run.drafted


def test_counts_add_up_to_the_text():
    target, draft = pair(0.8)
    for num_draft in (1, 3, 6):
        run = generate_speculative(
            target, ModelDrafter(draft, 1.0), [2, 7], 37, num_draft, 1.0, np.random.default_rng(4)
        )
        assert len(run.tokens) == 37 == run.accepted + run.target_forwards


def test_a_step_asks_for_no_more_than_it_can_use():
    target, _ = pair(0.0)
    truth = generate_plain(target, [1, 2], 10, 0.0, np.random.default_rng(0))
    drafter = ScriptedDrafter(16, lambda length: truth[length - 2 :])
    run = generate_speculative(target, drafter, [1, 2], 10, 4, 0.0, np.random.default_rng(0))
    assert run.tokens == truth
    assert drafter.asked == [4, 4], "5 + 5 tokens"
    drafter = ScriptedDrafter(16, lambda length: truth[length - 2 :])
    run = generate_speculative(target, drafter, [1, 2], 8, 4, 0.0, np.random.default_rng(0))
    assert run.tokens == truth[:8]
    assert drafter.asked == [4, 2], "3 tokens are missing after the first step: 2 drafts and the bonus token"


def test_the_drafter_is_rolled_back_to_one_token_less_than_the_text():
    target, _ = pair(0.0)
    truth = generate_plain(target, [1, 2], 6, 0.0, np.random.default_rng(0))
    wrong = [(t + 1) % 16 for t in truth]
    drafter = ScriptedDrafter(16, lambda length: [truth[length - 2], *wrong[length - 1 :]] if length < 8 else [])
    run = generate_speculative(target, drafter, [1, 2], 6, 3, 0.0, np.random.default_rng(0))
    assert run.tokens == truth
    assert (run.target_forwards, run.accepted) == (3, 3)
    assert drafter.rollbacks[:2] == [3, 5]


def test_a_drafter_may_return_fewer_drafts_or_none():
    target, _ = pair(0.0)
    truth = generate_plain(target, [1, 2], 12, 0.0, np.random.default_rng(0))
    drafter = ScriptedDrafter(16, lambda length: truth[length - 2 : length - 1] if length % 3 == 0 else [])
    run = generate_speculative(target, drafter, [1, 2], 12, 4, 0.0, np.random.default_rng(0))
    assert run.tokens == truth
    assert run.drafted == run.accepted < 12


def test_eos_ends_the_text_even_inside_the_accepted_drafts():
    target, _ = pair(0.0)
    truth = generate_plain(target, [1, 2], 20, 0.0, np.random.default_rng(0))
    for stop in range(1, 12):
        eos = truth[stop]
        expected = truth[: truth.index(eos) + 1]
        drafter = ScriptedDrafter(16, lambda length: truth[length - 2 :])
        run = generate_speculative(target, drafter, [1, 2], 20, 6, 0.0, np.random.default_rng(0), eos_id=eos)
        assert run.tokens == expected
        assert run.accepted == run.drafted == 6 * run.target_forwards, "the counts of the last step are kept whole"


def test_eos_in_a_dropped_draft_does_not_end_the_text():
    target, _ = pair(0.0)
    truth = generate_plain(target, [1, 2], 10, 0.0, np.random.default_rng(0))
    eos = next(token for token in range(16) if token not in truth)
    drafter = ScriptedDrafter(16, lambda length: [truth[length - 2], eos, eos])
    run = generate_speculative(target, drafter, [1, 2], 10, 3, 0.0, np.random.default_rng(0), eos_id=eos)
    assert run.tokens == truth


def test_token_0_can_be_the_eos():
    target, _ = pair(0.0)
    texts = [generate_plain(target, [first, 2], 40, 0.0, np.random.default_rng(0)) for first in range(16)]
    first, text = next((i, text) for i, text in enumerate(texts) if 0 in text[:-1])
    drafter = LookupDrafter(16, 2)
    run = generate_speculative(target, drafter, [first, 2], 40, 3, 0.0, np.random.default_rng(0), eos_id=0)
    assert run.tokens == text[: text.index(0) + 1]


def test_a_single_token_needs_no_draft():
    target, draft = pair(0.9)
    run = generate_speculative(target, ModelDrafter(draft, 0.0), [1, 2], 1, 5, 0.0, np.random.default_rng(0))
    assert (len(run.tokens), run.target_forwards, run.drafted) == (1, 1, 0)


def test_the_prompt_is_not_modified_and_the_context_may_be_filled():
    target, draft = pair(0.9)
    prompt = [1, 2, 3]
    run = generate_speculative(target, ModelDrafter(draft, 0.0), prompt, 125, 6, 0.0, np.random.default_rng(0))
    assert prompt == [1, 2, 3]
    assert len(run.tokens) == 125


@pytest.mark.parametrize(
    ("prompt", "max_new_tokens", "num_draft"), [([], 5, 2), ([1], 0, 2), ([1], 5, -1), ([1, 2], 127, 2)]
)
def test_generate_rejects_bad_arguments(prompt: list[int], max_new_tokens: int, num_draft: int):
    target, draft = pair(0.5)
    with pytest.raises(ValueError):
        generate_speculative(
            target, ModelDrafter(draft, 0.0), prompt, max_new_tokens, num_draft, 0.0, np.random.default_rng(0)
        )


# ------------------------------------------------------------------ expected_tokens, best_draft_length
def test_expected_tokens():
    assert expected_tokens(0.7, 4) == pytest.approx((1 - 0.7**5) / 0.3)
    assert expected_tokens(1.0, 4) == pytest.approx(5)
    assert expected_tokens(0.0, 4) == pytest.approx(1)
    assert expected_tokens(0.5, 0) == pytest.approx(1)


@pytest.mark.parametrize(("accept_prob", "num_draft"), [(-0.1, 2), (1.1, 2), (0.5, -1)])
def test_expected_tokens_rejects_bad_arguments(accept_prob: float, num_draft: int):
    with pytest.raises(ValueError):
        expected_tokens(accept_prob, num_draft)


def step_cost(sequences: int) -> Callable[[int], float]:
    """A target step with a knee: bandwidth sets the time until compute takes over."""
    return lambda k: 0.002 + max(0.006, 0.00003 * sequences * (k + 1))


def test_best_draft_length_against_brute_force():
    for accept_prob in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0):
        for sequences in (1, 16, 64, 256):
            cost = step_cost(sequences)
            rates = [sum(accept_prob**i for i in range(k + 1)) / (k * 0.001 + cost(k)) for k in range(13)]
            assert best_draft_length(accept_prob, 0.001, cost, 12) == int(np.argmax(rates))


def test_best_draft_length_charges_one_draft_step_per_draft():
    # K = 0: 1 / 1 = 1 token/s, and K = 1: 1.5 / (0.6 + 1) = 0.94. With K + 1 draft steps, K = 1 would win.
    assert best_draft_length(0.5, 0.6, lambda k: 1.0, 1) == 0


def test_best_draft_length_can_be_zero_under_load():
    assert best_draft_length(0.5, 0.001, step_cost(1), 12) > 0
    assert best_draft_length(0.5, 0.001, step_cost(1024), 12) == 0


def test_best_draft_length_tries_every_length():
    # Graphs exist for 1 and 5 tokens only, so K = 1 costs as much as K = 4: stopping at the first drop finds 0.
    assert best_draft_length(0.6, 0.0, lambda k: 1.0 if k == 0 else 2.0, 4) == 4


def test_best_draft_length_ties_and_limits():
    assert best_draft_length(0.0, 0.0, lambda k: 1.0, 5) == 0, "equal rates: the smallest K"
    assert best_draft_length(1.0, 0.0, lambda k: 1.0, 5) == 5
    assert best_draft_length(1.0, 0.0, lambda k: 1.0, 0) == 0


def test_best_draft_length_rejects_bad_arguments():
    for args in ((0.5, -1.0, lambda k: 1.0, 3), (0.5, 1.0, lambda k: 1.0, -1), (0.5, 0.0, lambda k: float(k < 2), 3)):
        with pytest.raises(ValueError):
            best_draft_length(*args)
