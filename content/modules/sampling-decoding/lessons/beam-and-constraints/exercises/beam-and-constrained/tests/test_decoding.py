import itertools
import math
import re

import numpy as np
import pytest
from decoding import (
    DEAD,
    Constrained,
    Dfa,
    Hypothesis,
    StopMatcher,
    allowed_mask,
    beam_search,
    constrained_decode,
    live_states,
    token_table,
)

NEG_INF = -math.inf
CHI2_9999 = {1: 15.14, 2: 18.42, 3: 21.11, 4: 23.51, 5: 25.74, 6: 27.86, 7: 29.88, 8: 31.83, 9: 33.72}


def log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = z[np.isfinite(z)].max()
    return z - m - math.log(np.exp(z - m).sum())


class RandomModel:
    """Next-token log-probs that depend on the whole prefix, seeded by it, so no shortcut beats real search."""

    def __init__(self, vocab_size=4, seed=0, scale=1.5, eos=0, eos_bias=0.0):
        self.vocab_size, self.seed, self.scale, self.eos, self.eos_bias = vocab_size, seed, scale, eos, eos_bias
        self.calls = []

    def __call__(self, prefix):
        self.calls.append(tuple(prefix))
        z = np.random.default_rng([self.seed, *(t + 1 for t in prefix)]).normal(0.0, self.scale, self.vocab_size)
        z[self.eos] += self.eos_bias
        return log_softmax(z)


class TableModel:
    """Log-probs from a dict keyed by the generated prefix (the prompt is stripped); unknown prefixes give default."""

    def __init__(self, table, default, prompt_len=0):
        self.table, self.default, self.prompt_len = table, default, prompt_len

    def __call__(self, prefix):
        probs = self.table.get(tuple(prefix[self.prompt_len :]), self.default)
        with np.errstate(divide="ignore"):
            return np.log(np.asarray(probs, dtype=np.float64))


def score(logprob, length, alpha):
    return logprob / length**alpha


def brute_force(model, prompt, eos, vocab_size, max_new, alpha):
    """Every complete output: ends with eos before max_new tokens, or has exactly max_new tokens."""
    results = []

    def walk(tokens, logprob):
        lp = model(tuple(prompt) + tokens)
        for t in range(vocab_size):
            if not np.isfinite(lp[t]):
                continue
            new, new_lp = tokens + (t,), logprob + lp[t]
            if t == eos or len(new) == max_new:
                results.append((score(new_lp, len(new), alpha), new))
            else:
                walk(new, new_lp)

    walk((), 0.0)
    return sorted(results, key=lambda r: -r[0])


def reference_beam_no_early_stop(model, prompt, eos, k, max_new, alpha):
    """Same candidate rules as the spec, but always runs to max_new_tokens and ranks every final at the end."""
    live, finals = [((), 0.0)], []
    for step in range(1, max_new + 1):
        cands = []
        for rank, (tokens, lp) in enumerate(live):
            nxt = model(tuple(prompt) + tokens)
            cands += [(lp + nxt[t], rank, t) for t in range(len(nxt)) if np.isfinite(nxt[t])]
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        new_live = []
        for pos, (lp, rank, t) in enumerate(cands):
            tokens = live[rank][0] + (t,)
            if step == max_new or t == eos:
                if pos < k:
                    finals.append((score(lp, len(tokens), alpha), tokens))
            elif len(new_live) < k:
                new_live.append((tokens, lp))
        live = new_live
        if not live:
            break
    return sorted(finals, key=lambda r: -r[0])[:k]


def as_pairs(hyps):
    return [(h.score, h.tokens) for h in hyps]


def assert_same_ranking(got, want):
    assert [t for _, t in got] == [t for _, t in want]
    np.testing.assert_allclose([s for s, _ in got], [s for s, _ in want], rtol=1e-12)


# ---------------------------------------------------------------- beam search


class TestBeamSearch:
    def test_width_one_with_early_stopping_is_greedy(self):
        for seed in range(6):
            model = RandomModel(vocab_size=5, seed=seed, eos_bias=-0.5)
            tokens, lp = (), 0.0
            for _ in range(8):
                nxt = model((7,) + tokens)
                t = int(np.argmax(nxt))
                tokens, lp = tokens + (t,), lp + nxt[t]
                if t == 0:
                    break
            hyps = beam_search(model, [7], 0, 1, 8, early_stopping=True)
            assert len(hyps) == 1 and hyps[0].tokens == tokens
            assert hyps[0].logprob == pytest.approx(lp, abs=1e-12)

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, -0.5])
    def test_huge_beam_equals_brute_force(self, alpha):
        model = RandomModel(vocab_size=4, seed=3)
        want = brute_force(model, [2], 0, 4, 4, alpha)
        got = beam_search(model, [2], 0, 300, 4, length_penalty=alpha)
        assert len(got) == len(want) == 1 + 3 + 9 + 27 * 4
        assert_same_ranking(as_pairs(got), want)

    def test_exact_stopping_returns_what_running_to_the_end_returns(self):
        for seed, k, alpha, bias in itertools.product(range(5), [1, 2, 3], [-1.0, 0.0, 1.0, 2.0], [1.0, 0.0]):
            model = RandomModel(vocab_size=6, seed=seed, eos_bias=bias)
            got = beam_search(model, [1, 2], 0, k, 7, length_penalty=alpha)
            want = reference_beam_no_early_stop(RandomModel(6, seed, eos_bias=bias), [1, 2], 0, k, 7, alpha)
            assert_same_ranking(as_pairs(got), want)

    def test_exact_stopping_saves_model_calls(self):
        model = RandomModel(vocab_size=6, seed=1, eos_bias=2.0)
        beam_search(model, [], 0, 2, 12, length_penalty=0.0)
        # running every step costs 1 + 2 * 11 = 23 calls; the exact bound stops much earlier
        assert len(model.calls) < 1 + 2 * 11

    def test_hypothesis_fields_are_consistent_with_the_model(self):
        model = RandomModel(vocab_size=5, seed=8, eos_bias=0.5)
        hyps = beam_search(model, [3], 0, 3, 6, length_penalty=0.7)
        assert all(isinstance(h, Hypothesis) for h in hyps)
        assert [h.score for h in hyps] == sorted((h.score for h in hyps), reverse=True)
        for h in hyps:
            lp = sum(model((3,) + h.tokens[:i])[t] for i, t in enumerate(h.tokens))
            assert h.logprob == pytest.approx(lp, abs=1e-12)
            assert h.score == pytest.approx(h.logprob / len(h.tokens) ** 0.7, abs=1e-12)
            assert h.finished == (h.tokens[-1] == 0)
            assert h.finished or len(h.tokens) == 6
            assert 0 not in h.tokens[:-1]

    def test_model_sees_prompt_plus_generated_tokens(self):
        model = RandomModel(vocab_size=4, seed=2)
        beam_search(model, [9, 9], 0, 2, 3)
        assert model.calls[0] == (9, 9)
        assert all(c[:2] == (9, 9) and len(c) <= 4 for c in model.calls)

    def test_no_length_penalty_prefers_the_empty_output(self):
        # the empty output has p = 0.4; the best non-empty one, (1, 1, 0), has 0.6 * 0.5 * 0.9 = 0.27
        model = TableModel({(): [0.4, 0.6, 0.0], (1,): [0.0, 0.5, 0.5]}, [0.9, 0.1, 0.0])
        best0 = beam_search(model, [], 0, 2, 5, length_penalty=0.0)[0]
        assert best0.tokens == (0,)
        best1 = beam_search(model, [], 0, 2, 5, length_penalty=1.0)[0]
        assert best1.tokens == (1, 1, 0)

    def test_eos_below_the_top_k_candidates_is_dropped(self):
        model = TableModel({(): [0.4, 0.6, 0.0], (1,): [0.0, 0.5, 0.5]}, [0.0, 0.5, 0.5])
        hyps = beam_search(model, [], 0, 1, 3, length_penalty=0.0)
        assert all(not h.finished for h in hyps)
        assert hyps[0].tokens == (1, 1, 1)

    def test_eos_inside_the_top_k_finishes(self):
        model = TableModel({(): [0.4, 0.6, 0.0], (1,): [0.0, 0.5, 0.5]}, [0.0, 0.5, 0.5])
        hyps = beam_search(model, [], 0, 2, 3, length_penalty=0.0)
        assert (0,) in [h.tokens for h in hyps]

    def test_early_stopping_true_can_stop_before_the_best(self):
        # (0,) finishes at step 1 with score log(0.5) / 1 = -0.693; (1, 0) finishes later with log(0.45) / 2 = -0.399
        model = TableModel({(): [0.5, 0.5, 0.0], (1,): [0.9, 0.1, 0.0]}, [1.0, 0.0, 0.0])
        eager = beam_search(model, [], 0, 1, 4, length_penalty=1.0, early_stopping=True)
        exact = beam_search(model, [], 0, 1, 4, length_penalty=1.0, early_stopping=False)
        assert eager[0].tokens == (0,)
        assert exact[0].tokens == (1, 0)

    def test_ties_break_by_parent_rank_then_token(self):
        model = TableModel({}, [0.0, 0.25, 0.25, 0.25, 0.25])
        hyps = beam_search(model, [], 0, 3, 2, length_penalty=0.0)
        assert [h.tokens for h in hyps] == [(1, 1), (1, 2), (1, 3)]

    def test_never_picks_impossible_tokens(self):
        model = TableModel({}, [0.2, 0.0, 0.8, 0.0])
        for h in beam_search(model, [], 0, 3, 4, length_penalty=1.0):
            assert 1 not in h.tokens and 3 not in h.tokens

    def test_model_calls_per_step_are_at_most_the_beam_width(self):
        model = RandomModel(vocab_size=5, seed=4)
        beam_search(model, [], 0, 3, 6)
        lengths = [len(c) for c in model.calls]
        assert all(lengths.count(n) <= 3 for n in set(lengths))

    def test_validation(self):
        model = RandomModel()
        with pytest.raises(ValueError):
            beam_search(model, [], 0, 0, 3)
        with pytest.raises(ValueError):
            beam_search(model, [], 0, 2, 0)
        with pytest.raises(ValueError):
            beam_search(lambda p: np.array([0.5, -1.0]), [], 0, 2, 3)
        with pytest.raises(ValueError):
            beam_search(lambda p: np.array([math.nan, -1.0]), [], 0, 2, 3)
        with pytest.raises(ValueError):
            beam_search(lambda p: np.zeros((2, 2)), [], 0, 2, 3)

    def test_does_not_mutate_the_prompt(self):
        prompt = [3, 1]
        beam_search(RandomModel(), prompt, 0, 2, 3)
        assert prompt == [3, 1]


# ---------------------------------------------------------------- automata


def finite_language_dfa(words):
    """A trie automaton accepting exactly the given strings."""
    transitions, accept, n = {}, set(), 1
    for word in words:
        state = 0
        for char in word:
            if (state, char) not in transitions:
                transitions[(state, char)] = n
                n += 1
            state = transitions[(state, char)]
        accept.add(state)
    return Dfa(n_states=n, start=0, accept=frozenset(accept), transitions=transitions)


def integer_dfa():
    """-?(0|[1-9][0-9]*): 0 start, 1 after '-', 2 after a leading 0 (accept), 3 inside a number (accept)."""
    t = {(0, "-"): 1, (0, "0"): 2, (1, "0"): 2}
    for d in "123456789":
        t[(0, d)] = t[(1, d)] = 3
    for d in "0123456789":
        t[(3, d)] = 3
    return Dfa(n_states=4, start=0, accept=frozenset({2, 3}), transitions=t)


INT_RE = re.compile(r"-?(0|[1-9][0-9]*)")
INT_VOCAB = ["<eos>", "-", "0", "1", "12", "7", "05", "9a", "-3", "00", "34", "x", "-0", "8"]
JSON_WORDS = ['{"ok":true}', '{"ok":false}', '{"id":7}']
JSON_VOCAB = ["<eos>", '{"', "ok", "id", '":', "true", "false", "}", "7", "tr", "ue}", "o", '{"ok', "a"]


def walk(dfa, state, text):
    for ch in text:
        state = dfa.transitions.get((state, ch), -1)
        if state == -1:
            return -1
    return state


class TestTokenTable:
    def test_matches_walking_characters(self):
        for dfa, vocab in [(integer_dfa(), INT_VOCAB), (finite_language_dfa(JSON_WORDS), JSON_VOCAB)]:
            table = token_table(dfa, vocab, 0)
            assert table.shape == (dfa.n_states, len(vocab)) and table.dtype == np.int64
            for s in range(dfa.n_states):
                for t in range(1, len(vocab)):
                    assert table[s, t] == walk(dfa, s, vocab[t])
            assert (table[:, 0] == DEAD).all()

    def test_multi_character_tokens_cross_states(self):
        table = token_table(integer_dfa(), INT_VOCAB, 0)
        assert table[0, INT_VOCAB.index("-3")] == 3
        assert table[0, INT_VOCAB.index("05")] == DEAD
        assert table[3, INT_VOCAB.index("05")] == 3
        assert table[0, INT_VOCAB.index("9a")] == DEAD

    def test_validation(self):
        with pytest.raises(ValueError):
            token_table(integer_dfa(), ["<eos>", ""], 0)
        with pytest.raises(ValueError):
            token_table(integer_dfa(), ["<eos>", "1"], 2)


def test_eos_column_is_never_walked():
    table = token_table(integer_dfa(), ["7", "1"], 0)  # the eos string looks like a digit but is not text
    assert (table[:, 0] == DEAD).all() and table[0, 1] == 3
    assert (token_table(integer_dfa(), ["", "1"], 0)[:, 0] == DEAD).all()


class TestMasks:
    def test_states_that_need_a_missing_character_are_not_live(self):
        dfa = finite_language_dfa(["ab", "cd"])
        vocab = ["<eos>", "a", "b", "c"]  # no "d": "c" leads to a dead end
        live = live_states(token_table(dfa, vocab, 0), dfa)
        after_c = dfa.transitions[(0, "c")]
        assert not live[after_c]
        assert live[0] and live[dfa.transitions[(0, "a")]]
        mask = allowed_mask(token_table(dfa, vocab, 0), live, dfa, 0, 0)
        assert mask.tolist() == [False, True, False, False]

    def test_live_uses_token_steps_not_single_characters(self):
        dfa = finite_language_dfa(["abc"])
        vocab = ["<eos>", "ab", "bc"]  # "ab" leads to the state after "ab", where "c" alone is not a token
        live = live_states(token_table(dfa, vocab, 0), dfa)
        assert live.tolist() == [False, True, False, True]

    def test_eos_only_in_accepting_states(self):
        dfa = integer_dfa()
        table = token_table(dfa, INT_VOCAB, 0)
        live = live_states(table, dfa)
        assert not allowed_mask(table, live, dfa, 0, 0)[0]
        assert not allowed_mask(table, live, dfa, 1, 0)[0]
        assert allowed_mask(table, live, dfa, 3, 0)[0]
        start = allowed_mask(table, live, dfa, 0, 0)
        assert [INT_VOCAB[t] for t in np.flatnonzero(start)] == ["-", "0", "1", "12", "7", "-3", "34", "-0", "8"]
        after_zero = allowed_mask(table, live, dfa, 2, 0)
        assert np.flatnonzero(after_zero).tolist() == [0]


def logits_model(vocab_size, seed):
    def next_logits(tokens):
        return np.random.default_rng([seed, *(t + 1 for t in tokens)]).normal(0.0, 2.0, vocab_size)

    return next_logits


def reference_constrained(next_logits, dfa, vocab, eos, max_new, rng):
    state, tokens, text = dfa.start, [], ""
    for _ in range(max_new):
        z = np.array(next_logits(tuple(tokens)), dtype=np.float64)
        for t in range(len(vocab)):
            if t == eos:
                ok = state in dfa.accept
            else:
                ok = walk(dfa, state, vocab[t]) != -1  # every state of the integer automaton is live
            if not ok:
                z[t] = NEG_INF
        if rng is None:
            t = int(np.argmax(z))
        else:
            p = np.exp(z - z.max())
            cdf = np.cumsum(p / p.sum())
            t = min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), int(np.flatnonzero(p > 0)[-1]))
        tokens.append(t)
        if t == eos:
            return tuple(tokens), text, True
        text += vocab[t]
        state = walk(dfa, state, vocab[t])
    return tuple(tokens), text, False


class TestConstrainedDecode:
    def test_greedy_output_matches_the_regex_and_the_reference(self):
        for seed in range(10):
            model = logits_model(len(INT_VOCAB), seed)
            out = constrained_decode(model, integer_dfa(), INT_VOCAB, 0, 12)
            assert isinstance(out, Constrained)
            assert (out.tokens, out.text, out.finished) == reference_constrained(
                model, integer_dfa(), INT_VOCAB, 0, 12, None
            )
            if out.finished:
                assert INT_RE.fullmatch(out.text)

    def test_sampling_follows_the_exact_procedure(self):
        for seed in range(30):
            model = logits_model(len(INT_VOCAB), seed % 4)
            got = constrained_decode(model, integer_dfa(), INT_VOCAB, 0, 10, np.random.default_rng(seed))
            want = reference_constrained(model, integer_dfa(), INT_VOCAB, 0, 10, np.random.default_rng(seed))
            assert (got.tokens, got.text, got.finished) == want

    def test_every_finished_sample_is_valid_json(self):
        dfa = finite_language_dfa(JSON_WORDS)
        rng = np.random.default_rng(0)
        seen = set()
        for seed in range(200):
            out = constrained_decode(logits_model(len(JSON_VOCAB), seed), dfa, JSON_VOCAB, 0, 20, rng)
            assert out.finished and out.text in JSON_WORDS
            seen.add(out.text)
        assert seen == set(JSON_WORDS)

    def test_first_token_distribution_is_the_renormalised_mask(self):
        z = np.random.default_rng(5).normal(0.0, 1.0, len(INT_VOCAB))
        dfa = integer_dfa()
        table = token_table(dfa, INT_VOCAB, 0)
        mask = allowed_mask(table, live_states(table, dfa), dfa, 0, 0)
        probs = np.where(mask, np.exp(z), 0.0)
        probs /= probs.sum()
        rng = np.random.default_rng(77)
        firsts = np.array([constrained_decode(lambda t: z, dfa, INT_VOCAB, 0, 1, rng).tokens[0] for _ in range(8000)])
        observed = np.bincount(firsts, minlength=len(INT_VOCAB))
        assert np.all(observed[~mask] == 0)
        expected = 8000 * probs[mask]
        chi2 = float(((observed[mask] - expected) ** 2 / expected).sum())
        assert chi2 < CHI2_9999[int(mask.sum()) - 1]

    def test_cut_by_max_new_tokens(self):
        def always_digits(tokens):
            z = np.full(len(INT_VOCAB), -5.0)
            z[INT_VOCAB.index("34")] = 5.0
            return z

        out = constrained_decode(always_digits, integer_dfa(), INT_VOCAB, 0, 3)
        assert out.tokens == (10, 10, 10) and out.text == "343434" and not out.finished

    def test_errors(self):
        dfa = finite_language_dfa(["ab"])
        with pytest.raises(ValueError):
            constrained_decode(lambda t: np.zeros(3), dfa, ["<eos>", "a", "c"], 0, 5)
        banned = np.array([0.0, NEG_INF, 0.0])
        with pytest.raises(RuntimeError):
            constrained_decode(lambda t: banned, dfa, ["<eos>", "a", "b"], 0, 5)
        with pytest.raises(ValueError):
            constrained_decode(lambda t: np.zeros(3), dfa, ["<eos>", "a", "b"], 0, 0)
        for wrong in [np.zeros(4), np.zeros(1)]:  # a (1,) row would broadcast silently against the mask
            with pytest.raises(ValueError):
                constrained_decode(lambda t, z=wrong: z, dfa, ["<eos>", "a", "b"], 0, 5)


# ---------------------------------------------------------------- stop strings


def reference_stop(pieces, stops):
    """Character by character: stop as soon as the text so far ends with a stop string (first listed wins)."""
    text = ""
    for piece in pieces:
        for ch in piece:
            text += ch
            for s in stops:
                if text.endswith(s):
                    return text[: len(text) - len(s)], s
    return text, None


class TestStopMatcher:
    def test_stop_inside_one_piece(self):
        m = StopMatcher(["\n\n"])
        assert m.push("Hello\n\nworld") == "Hello"
        assert m.stopped and m.matched == "\n\n"

    def test_stop_spanning_three_tokens(self):
        m = StopMatcher(["</answer>"])
        out = [m.push(p) for p in ["42", "</", "ans", "wer>"]]
        assert "".join(out) == "42" and m.matched == "</answer>"

    def test_partial_match_is_held_then_released(self):
        m = StopMatcher(["STOP"])
        assert m.push("go ST") == "go "
        assert m.push("OP") == ""
        m = StopMatcher(["STOP"])
        assert m.push("go ST") == "go "
        assert m.push("ART") == "START"
        assert m.finish() == ""

    def test_overlapping_prefix(self):
        m = StopMatcher(["aab"])
        out = [m.push(c) for c in "aaab"]
        assert "".join(out) == "a" and m.matched == "aab"

    def test_earliest_end_wins_then_list_order(self):
        m = StopMatcher(["xyz123", "z1"])
        assert m.push("abxyz123") == "abxy" and m.matched == "z1"
        m = StopMatcher(["b", "ab"])
        assert m.push("cab") == "ca" and m.matched == "b"
        m = StopMatcher(["ab", "b"])
        assert m.push("cab") == "c" and m.matched == "ab"

    def test_finish_flushes_and_misuse_raises(self):
        m = StopMatcher(["###"])
        assert m.push("a#") == "a"
        assert m.push("#") == ""
        assert m.finish() == "##"
        m = StopMatcher(["x"])
        m.push("x")
        with pytest.raises(RuntimeError):
            m.push("y")
        with pytest.raises(RuntimeError):
            m.finish()
        with pytest.raises(ValueError):
            StopMatcher(["ok", ""])

    def test_no_stops_passes_everything_through(self):
        m = StopMatcher([])
        assert m.push("abc") == "abc" and m.finish() == "" and not m.stopped

    def test_random_streams_match_the_character_reference(self):
        rng = np.random.default_rng(3)
        alphabet = list("ab<>/ ")
        stops = ["</a>", "bb", "a b<"]
        for _ in range(300):
            text = "".join(rng.choice(alphabet, size=int(rng.integers(1, 25))))
            cuts = sorted(rng.choice(np.arange(1, len(text)), size=min(3, len(text) - 1), replace=False).tolist())
            pieces = [text[i:j] for i, j in zip([0, *cuts], [*cuts, len(text)])]
            m = StopMatcher(stops)
            emitted, so_far = "", ""
            for piece in pieces:
                emitted += m.push(piece)
                so_far += piece
                if m.stopped:
                    break
                held = len(so_far) - len(emitted)
                longest = max([n for s in stops for n in range(1, len(s)) if so_far.endswith(s[:n])] + [0])
                assert held == longest, (pieces, so_far, emitted)
            if not m.stopped:
                emitted += m.finish()
            want_text, want_stop = reference_stop(pieces, stops)
            assert (emitted, m.matched) == (want_text, want_stop), pieces
