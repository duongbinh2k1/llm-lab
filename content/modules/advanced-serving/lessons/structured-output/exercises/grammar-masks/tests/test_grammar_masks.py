from __future__ import annotations

import itertools

import numpy as np
import pytest
from grammar_masks import (
    BITS,
    CompileCache,
    Entry,
    Outcome,
    Pda,
    Stack,
    Vocabulary,
    Words,
    advance,
    apply_masks,
    batch_masks,
    build_entry,
    classify,
    fill_row,
    fill_time,
    mask_words,
    nested_lists,
    pack_bits,
    step_time,
)

PDA = nested_lists()
ALPHABET = '"[],abc'
# Every text of one to three characters, then special tokens: 399 + 3 tokens, so rows have 13 words.
TOKENS = ["".join(chars) for n in (1, 2, 3) for chars in itertools.product(ALPHABET, repeat=n)]
VOCAB = Vocabulary((*TOKENS, "", "", ""), eos_id=len(TOKENS) + 1)
SIZE = len(VOCAB.tokens)


def reachable_stacks(max_depth: int) -> set[Stack]:
    """Every stack that some text leads to, up to a depth."""
    found: set[Stack] = {(PDA.start,)}
    frontier = [(PDA.start,)]
    while frontier:
        stack = frontier.pop()
        for (state, _), replacement in PDA.moves.items():
            after = stack[:-1] + replacement
            if stack and stack[-1] == state and len(after) <= max_depth and after not in found:
                found.add(after)
                frontier.append(after)
    return found


def walk(stack: Stack, text: str) -> Stack | None:
    """The reference automaton of the tests."""
    states = list(stack)
    for character in text:
        if not states or (states[-1], character) not in PDA.moves:
            return None
        states[-1:] = PDA.moves[states[-1], character]
    return tuple(states)


def allowed_ids(row: Words, size: int = SIZE) -> list[int]:
    return [i for i in range(size) if int(row[i // BITS]) >> (i % BITS) & 1]


def expected_ids(stack: Stack) -> list[int]:
    if not stack:
        return [VOCAB.eos_id]
    return [i for i, token in enumerate(VOCAB.tokens) if token and walk(stack, token) is not None]


@pytest.fixture(scope="module")
def entries() -> dict[str, Entry]:
    return {state: build_entry(PDA, state, VOCAB) for state in PDA.states}


class TestAdvance:
    @pytest.mark.parametrize("text", ['"ab"', "[]", '["a",["b"],[]]', '[[],""]'])
    def test_complete_texts_empty_the_stack(self, text: str) -> None:
        assert advance(PDA, ("V",), text) == ()

    @pytest.mark.parametrize("text", ["a", "]", "[,", '["a"b', '["a",]', '""a', "[]]"])
    def test_wrong_texts(self, text: str) -> None:
        assert advance(PDA, ("V",), text) is None

    def test_unfinished_text_leaves_what_is_still_open(self) -> None:
        assert advance(PDA, ("V",), '[["a') == ("C", "C", "Q")

    def test_no_text(self) -> None:
        assert advance(PDA, ("C", "Q"), "") == ("C", "Q")
        assert advance(PDA, (), "") == ()

    def test_same_as_the_reference(self) -> None:
        for stack in reachable_stacks(4):
            for token in TOKENS:
                assert advance(PDA, stack, token) == walk(stack, token)


class TestClassify:
    @pytest.mark.parametrize(
        ("top", "token", "outcome"),
        [
            ("Q", "ab", Outcome.ACCEPT),
            ("Q", '"', Outcome.ACCEPT),
            ("Q", '",', Outcome.DEPENDS),
            ("Q", '""', Outcome.DEPENDS),
            ("Q", "a[", Outcome.REJECT),
            ("C", "]", Outcome.ACCEPT),
            ("C", "]]", Outcome.DEPENDS),
            ("C", ",]", Outcome.REJECT),
            ("F", '"a",', Outcome.ACCEPT),
            ("F", '"a"]', Outcome.ACCEPT),
            ("F", '"a"],', Outcome.DEPENDS),
            ("V", "[]", Outcome.ACCEPT),
        ],
    )
    def test_hand_worked_cases(self, top: str, token: str, outcome: Outcome) -> None:
        assert classify(PDA, top, token) is outcome

    def test_verdicts_hold_for_every_stack_with_this_top(self) -> None:
        stacks = [stack for stack in reachable_stacks(5) if stack]
        for token in TOKENS:
            for stack in stacks:
                outcome = classify(PDA, stack[-1], token)
                if outcome is not Outcome.DEPENDS:
                    assert (walk(stack, token) is not None) == (outcome is Outcome.ACCEPT)

    def test_depends_is_used_only_after_the_top_is_gone(self) -> None:
        for state in PDA.states:
            for token in TOKENS:
                popped = any(walk((state,), token[:cut]) == () for cut in range(1, len(token)))
                assert (classify(PDA, state, token) is Outcome.DEPENDS) == popped

    def test_another_automaton(self) -> None:
        pda = Pda("A", {("A", "x"): ("B", "A"), ("A", "y"): (), ("B", "z"): ()})
        assert classify(pda, "A", "xyz") is Outcome.ACCEPT
        assert classify(pda, "A", "xyzz") is Outcome.DEPENDS
        assert classify(pda, "A", "xyy") is Outcome.REJECT


class TestPackBits:
    def test_lowest_bit_is_token_zero(self) -> None:
        assert pack_bits([0, 5, 31, 32], 40).tolist() == [2**0 + 2**5 + 2**31, 1]

    def test_shape_and_type(self) -> None:
        assert pack_bits([], 128_256).shape == (4008,)
        assert pack_bits([], 33).shape == (2,)
        assert pack_bits([1], 32).dtype == np.uint32

    def test_order_does_not_matter(self) -> None:
        assert pack_bits([7, 3], 10).tolist() == pack_bits([3, 7], 10).tolist() == [136]


class TestBuildEntry:
    @pytest.mark.parametrize("state", ["C", "F", "Q", "V"])
    def test_groups_match_classify(self, state: str, entries: dict[str, Entry]) -> None:
        verdicts = [classify(PDA, state, token) for token in TOKENS]
        accepted = [i for i, verdict in enumerate(verdicts) if verdict is Outcome.ACCEPT]
        assert allowed_ids(entries[state].accepted) == accepted
        assert list(entries[state].depends) == [i for i, v in enumerate(verdicts) if v is Outcome.DEPENDS]

    def test_special_tokens_are_in_neither_group(self, entries: dict[str, Entry]) -> None:
        for entry in entries.values():
            assert all(i < len(TOKENS) for i in (*allowed_ids(entry.accepted), *entry.depends))


class TestFillRow:
    def test_equals_a_walk_over_the_whole_vocabulary(self, entries: dict[str, Entry]) -> None:
        for stack in reachable_stacks(4):
            row = np.zeros(mask_words(SIZE), dtype=np.uint32)
            fill_row(PDA, stack, entries, VOCAB, row)
            assert allowed_ids(row) == expected_ids(stack), stack

    def test_old_content_disappears(self, entries: dict[str, Entry]) -> None:
        for stack in [(), ("V",), ("C", "Q")]:
            row = np.full(mask_words(SIZE), 0xFFFFFFFF, dtype=np.uint32)
            fill_row(PDA, stack, entries, VOCAB, row)
            assert allowed_ids(row) == expected_ids(stack)

    def test_end_token_only_when_the_text_is_complete(self, entries: dict[str, Entry]) -> None:
        for stack in reachable_stacks(3):
            row = np.zeros(mask_words(SIZE), dtype=np.uint32)
            fill_row(PDA, stack, entries, VOCAB, row)
            assert (VOCAB.eos_id in allowed_ids(row)) == (stack == ())

    def test_returns_the_number_of_tokens_walked(self, entries: dict[str, Entry]) -> None:
        row = np.zeros(mask_words(SIZE), dtype=np.uint32)
        assert fill_row(PDA, ("C", "Q"), entries, VOCAB, row) == len(entries["Q"].depends)
        assert fill_row(PDA, (), entries, VOCAB, row) == 0

    def test_settled_tokens_are_taken_from_the_entry(self) -> None:
        # A made-up entry: whatever it accepts is accepted without a second look, only token 2 is checked.
        vocab = Vocabulary(("a", "[", '",', '"]', ""), 4)
        entry = Entry(pack_bits([1], 5), (2,))
        row = np.zeros(1, dtype=np.uint32)
        assert fill_row(PDA, ("C", "Q"), {"Q": entry}, vocab, row) == 1
        assert allowed_ids(row, 5) == [1, 2]

    def test_the_entry_is_not_changed(self, entries: dict[str, Entry]) -> None:
        before = entries["Q"].accepted.copy()
        fill_row(PDA, ("C", "Q"), entries, VOCAB, np.zeros(mask_words(SIZE), dtype=np.uint32))
        assert (entries["Q"].accepted == before).all()


class TestBatch:
    def test_each_row_is_its_own(self, entries: dict[str, Entry]) -> None:
        stacks: list[Stack | None] = [("V",), None, ("C", "C", "Q"), ()]
        rows = batch_masks(PDA, stacks, entries, VOCAB)
        assert rows.shape == (4, mask_words(SIZE))
        assert rows.dtype == np.uint32
        for row, stack in zip(rows, stacks, strict=True):
            assert allowed_ids(row) == (list(range(SIZE)) if stack is None else expected_ids(stack))

    def test_apply_masks(self) -> None:
        logits = np.arange(80.0).reshape(2, 40)
        rows = np.stack([pack_bits([0, 31, 32, 39], 40), pack_bits([7], 40)])
        masked = apply_masks(logits, rows)
        assert np.flatnonzero(np.isfinite(masked[0])).tolist() == [0, 31, 32, 39]
        assert np.flatnonzero(np.isfinite(masked[1])).tolist() == [7]
        assert masked[1, 7] == 47.0
        assert masked[0, 1] == -np.inf
        assert (logits == np.arange(80.0).reshape(2, 40)).all()

    def test_greedy_generation_always_ends_in_a_valid_text(self, entries: dict[str, Entry]) -> None:
        rng = np.random.default_rng(3)
        for _ in range(20):
            stack: Stack | None = ("V",)
            text = ""
            for _ in range(400):
                rows = batch_masks(PDA, [stack], entries, VOCAB)
                logits = rng.normal(size=(1, SIZE)) + np.array(
                    [2.0 * t.count("]") - 2.0 * t.count("[") for t in VOCAB.tokens]
                )
                token = int(apply_masks(logits, rows)[0].argmax())
                if token == VOCAB.eos_id:
                    break
                text += VOCAB.tokens[token]
                stack = walk(stack or (), VOCAB.tokens[token])
                assert stack is not None
            assert walk(("V",), text) == ()


class TestCompileCache:
    @staticmethod
    def cache(limit: int) -> CompileCache[str]:
        return CompileCache(limit, len)

    def test_compiles_once(self) -> None:
        cache, calls = self.cache(10), []

        def compile_grammar() -> str:
            calls.append(1)
            return "xxxx"

        assert [cache.get("a", compile_grammar) for _ in range(3)] == ["xxxx"] * 3
        assert (len(calls), cache.used_bytes) == (1, 4)

    def test_least_recently_used_leaves_first(self) -> None:
        cache = self.cache(10)
        cache.get("a", lambda: "a" * 4)
        cache.get("b", lambda: "b" * 4)
        cache.get("a", lambda: "never")
        cache.get("c", lambda: "c" * 4)
        assert cache.used_bytes == 8
        assert cache.get("a", lambda: "new") == "aaaa"
        assert cache.get("b", lambda: "new") == "new"

    def test_several_leave_for_a_large_one(self) -> None:
        cache = self.cache(10)
        for key in "abc":
            cache.get(key, lambda: "xxx")
        cache.get("d", lambda: "d" * 9)
        assert cache.used_bytes == 9

    def test_exact_fit_stays(self) -> None:
        cache = self.cache(8)
        cache.get("a", lambda: "a" * 4)
        cache.get("b", lambda: "b" * 4)
        assert (cache.used_bytes, cache.get("a", lambda: "new")) == (8, "aaaa")

    def test_too_large_is_returned_but_not_stored(self) -> None:
        cache = self.cache(8)
        cache.get("a", lambda: "a" * 4)
        assert cache.get("big", lambda: "b" * 9) == "b" * 9
        assert cache.used_bytes == 4
        assert cache.get("a", lambda: "new") == "aaaa"
        assert cache.get("big", lambda: "again") == "again"

    def test_a_failed_compile_changes_nothing(self) -> None:
        cache = self.cache(8)
        cache.get("a", lambda: "a" * 8)

        def fail() -> str:
            raise ValueError("bad schema")

        with pytest.raises(ValueError, match="bad schema"):
            cache.get("b", fail)
        assert (cache.used_bytes, cache.get("a", lambda: "new")) == (8, "a" * 8)
        assert cache.get("b", lambda: "ok") == "ok"


class TestTime:
    def test_one_worker_adds_up(self) -> None:
        assert fill_time([1.0, 2.0, 3.0], 1) == pytest.approx(6.0)

    def test_rows_go_to_the_worker_that_is_free_first(self) -> None:
        assert fill_time([3.0, 1.0, 1.0, 1.0, 2.0], 2) == pytest.approx(5.0)
        assert fill_time([1.0] * 5, 4) == pytest.approx(2.0)

    def test_more_workers_than_rows_and_no_rows(self) -> None:
        assert fill_time([1.0, 4.0], 8) == pytest.approx(4.0)
        assert fill_time([], 2) == 0.0

    def test_rejects_no_worker(self) -> None:
        with pytest.raises(ValueError):
            fill_time([1.0], 0)

    def test_step_with_and_without_overlap(self) -> None:
        assert step_time(10.0, 3.0, 1.0, overlap=False) == pytest.approx(14.0)
        assert step_time(10.0, 3.0, 1.0, overlap=True) == pytest.approx(11.0)
        assert step_time(10.0, 25.0, 1.0, overlap=True) == pytest.approx(26.0)


def test_evicting_items_of_other_sizes_keeps_the_sum_right() -> None:
    cache: CompileCache[str] = CompileCache(10, len)
    for key, size in (("a", 2), ("b", 3), ("c", 5)):
        cache.get(key, lambda size=size: "x" * size)
    cache.get("d", lambda: "x" * 4)
    assert cache.used_bytes == 9, "a and b (5 bytes) leave, c (5) and d (4) stay"
    assert [cache.get(key, lambda: "") for key in ("c", "d")] == ["x" * 5, "x" * 4]
    assert cache.get("b", lambda: "") == ""


def test_rows_are_dealt_in_the_order_given() -> None:
    assert fill_time([3.0, 1.0, 1.0], 2) == pytest.approx(3.0)
    assert fill_time([1.0, 1.0, 3.0], 2) == pytest.approx(4.0)


def test_a_token_that_closes_more_levels_than_are_open() -> None:
    vocab = Vocabulary(('"]]', '"]]]', '"]]]]', ""), 3)
    entries = {"Q": build_entry(PDA, "Q", vocab)}
    row = np.zeros(1, dtype=np.uint32)
    for lists in (1, 2, 3, 4):
        assert fill_row(PDA, ("C",) * lists + ("Q",), entries, vocab, row) == 3
        assert allowed_ids(row, 4) == [i for i, closed in enumerate((2, 3, 4)) if closed <= lists]
