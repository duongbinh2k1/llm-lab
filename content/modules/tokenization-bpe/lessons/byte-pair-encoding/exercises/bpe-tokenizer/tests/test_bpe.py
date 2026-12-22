import ast
import itertools
import random
from collections import Counter
from pathlib import Path

import bpe as bpe_module
import pytest
from bpe import (
    N_BYTES,
    BPEModel,
    count_pairs,
    decode,
    encode,
    encode_piece,
    merge_word,
    pretokenize,
    token_bytes,
    train_bpe,
    word_counts,
)

CORPUS = (
    "Mô hình ngôn ngữ dự đoán token tiếp theo từ các token đứng trước. "
    "Tokenizer biến văn bản thành một dãy số nguyên trước khi mô hình nhìn thấy nó. "
    "Mỗi ký tự tiếng Việt có dấu chiếm hai hoặc ba byte trong UTF-8. "
    "Người dùng gửi câu hỏi, máy chủ trả lời từng token một. "
    "A language model predicts the next token from the tokens that come before it. "
    "The training data is cleaned, deduplicated and split into shards.\n"
) * 3
TOY = "low " * 5 + "lower " * 2 + "newest " * 6 + "widest " * 3


def _merge(word, pair, new_id):
    """The tests' own left-to-right, non-overlapping merge, so the references do not depend on merge_word."""
    out, i = [], 0
    while i < len(word):
        if word[i : i + 2] == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def reference_train(text, vocab_size):
    """Plain BPE: recount every pair after every merge."""
    words = Counter(tuple(p.encode("utf-8")) for p in pretokenize(text))
    merges = []
    while len(merges) < vocab_size - 256:
        counts = Counter()
        for word, freq in words.items():
            for i in range(len(word) - 1):
                counts[word[i], word[i + 1]] += freq
        if not counts:
            break
        top = max(counts.values())
        pair = min(p for p, c in counts.items() if c == top)
        new_id = 256 + len(merges)
        merges.append(pair)
        merged = Counter()
        for word, freq in words.items():
            merged[_merge(word, pair, new_id)] += freq
        words = merged
    return tuple(merges)


def reference_encode_piece(piece, merges):
    """Apply every merge in training order: slow but obviously right."""
    word = tuple(piece)
    for r, pair in enumerate(merges):
        word = _merge(word, pair, 256 + r)
    return list(word)


def random_text(seed, n=300):
    rng = random.Random(seed)
    alphabet = list("aăâbcdđeêghiklmnoôơpqrstuưvxy ,.") + ["ệ", "ữ", "ạ", "😀", "\n", "  ", "12", "_"]
    return "".join(rng.choice(alphabet) for _ in range(n))


@pytest.fixture(scope="module")
def model():
    return train_bpe(CORPUS, 256 + 120)


class TestCounting:
    def test_word_counts_are_byte_tuples_of_pieces(self):
        assert word_counts("ab ab, ab") == {(97, 98): 1, (32, 97, 98): 2, (44,): 1}

    def test_word_counts_of_vietnamese_use_utf8_bytes(self):
        assert word_counts("Việt") == {tuple("Việt".encode()): 1}

    def test_count_pairs_weights_by_frequency(self):
        assert count_pairs({(1, 2, 3): 2, (2, 3): 5}) == {(1, 2): 2, (2, 3): 7}

    def test_count_pairs_counts_overlapping_positions(self):
        assert count_pairs({(7, 7, 7): 1}) == {(7, 7): 2}

    def test_count_pairs_ignores_single_byte_words(self):
        assert count_pairs({(5,): 10}) == {}

    def test_count_pairs_does_not_mutate(self):
        words = {(1, 2): 3}
        count_pairs(words)
        assert words == {(1, 2): 3}


class TestMergeWord:
    @pytest.mark.parametrize(
        "word, pair, want",
        [
            ((1, 2, 3, 1, 2), (1, 2), (9, 3, 9)),
            ((1, 1, 1), (1, 1), (9, 1)),
            ((1, 1, 1, 1), (1, 1), (9, 9)),
            ((2, 1), (1, 2), (2, 1)),
            ((), (1, 2), ()),
        ],
    )
    def test_left_to_right_without_overlap(self, word, pair, want):
        assert merge_word(word, pair, 9) == want

    def test_returns_a_tuple(self):
        assert isinstance(merge_word((1, 2), (1, 2), 9), tuple)


class TestTraining:
    def test_toy_corpus_merges_by_hand(self):
        model = train_bpe(TOY, 256 + 5)
        table = token_bytes(model)
        assert [table[256 + r] for r in range(5)] == [b"es", b"est", b"lo", b"low", b" n"]

    def test_ties_go_to_the_smallest_pair(self):
        assert train_bpe("ba,ab", 257).merges == ((97, 98),)  # (a, b) and (b, a) both occur once

    @pytest.mark.parametrize("vocab_size", [256, 300, 400])
    def test_matches_plain_bpe(self, vocab_size):
        assert train_bpe(CORPUS, vocab_size).merges == reference_train(CORPUS, vocab_size)

    def test_matches_plain_bpe_on_random_text(self):
        for seed in range(4):
            text = random_text(seed)
            assert train_bpe(text, 256 + 60).merges == reference_train(text, 256 + 60)

    def test_stops_when_no_pair_is_left(self):
        model = train_bpe("aaaa", 1000)
        assert model.merges == ((97, 97), (256, 256))
        assert model.vocab_size == 258

    def test_counts_pairs_only_once(self, monkeypatch):
        calls = []
        original = bpe_module.count_pairs

        def counting(words):
            calls.append(1)
            return original(words)

        monkeypatch.setattr(bpe_module, "count_pairs", counting)
        model = bpe_module.train_bpe(CORPUS, 256 + 80)
        assert len(model.merges) == 80
        assert len(calls) == 1, "update the pair counts incrementally instead of recounting"

    def test_merges_only_the_words_that_contain_the_pair(self, monkeypatch):
        calls = []
        original = bpe_module.merge_word

        def counting(word, pair, new_id):
            calls.append(word)
            return original(word, pair, new_id)

        monkeypatch.setattr(bpe_module, "merge_word", counting)
        model = bpe_module.train_bpe(CORPUS, 256 + 80)
        assert model.merges == reference_train(CORPUS, 256 + 80)
        words, affected = Counter(tuple(p.encode("utf-8")) for p in pretokenize(CORPUS)), 0
        for r, pair in enumerate(model.merges):
            hit = {w for w in words if pair in itertools.pairwise(w)}
            affected += len(hit)
            words = Counter({(_merge(w, pair, 256 + r) if w in hit else w): f for w, f in words.items()})
        assert len(calls) == affected, "call merge_word once per word that contains the merged pair, and only then"

    def test_rejects_small_vocab(self):
        with pytest.raises(ValueError):
            train_bpe("abc", 255)

    def test_result_is_a_frozen_model(self, model):
        assert isinstance(model, BPEModel) and isinstance(model.merges, tuple)
        assert all(isinstance(p, tuple) and len(p) == 2 for p in model.merges)
        assert model.vocab_size == 256 + 120

    def test_every_merge_uses_existing_ids(self, model):
        for r, (left, right) in enumerate(model.merges):
            assert left < N_BYTES + r and right < N_BYTES + r


class TestTokenBytes:
    def test_bytes_then_concatenations(self, model):
        table = token_bytes(model)
        assert len(table) == model.vocab_size
        assert table[:256] == [bytes([i]) for i in range(256)]
        for r, (left, right) in enumerate(model.merges):
            assert table[256 + r] == table[left] + table[right]

    def test_no_duplicate_tokens(self, model):
        table = token_bytes(model)
        assert len(set(table)) == len(table)


class TestEncode:
    def test_piece_by_rank_matches_training_order(self, model):
        ranks = {pair: r for r, pair in enumerate(model.merges)}
        for piece in pretokenize(CORPUS + random_text(9)):
            data = piece.encode("utf-8")
            assert encode_piece(data, ranks) == reference_encode_piece(data, model.merges)

    def test_lowest_rank_first_not_leftmost(self):
        ranks = {(98, 99): 0, (97, 98): 1}  # "bc" outranks "ab"
        assert encode_piece(b"abc", ranks) == [97, 256]

    def test_piece_with_no_known_pair_stays_bytes(self):
        assert encode_piece("Ω!".encode(), {}) == list("Ω!".encode())

    def test_training_text_compresses(self, model):
        ids = encode(CORPUS, model)
        assert len(ids) < len(CORPUS.encode("utf-8")) / 2

    def test_never_merges_across_pieces(self, model):
        ids = encode(CORPUS, model)
        want = [i for piece in pretokenize(CORPUS) for i in encode_piece(piece.encode(), dict_ranks(model))]
        assert ids == want

    def test_empty_text(self, model):
        assert encode("", model) == []

    def test_encodes_each_piece_with_encode_piece(self, model, monkeypatch):
        calls = []
        original = bpe_module.encode_piece

        def recording(piece, ranks):
            calls.append(piece)
            return original(piece, ranks)

        monkeypatch.setattr(bpe_module, "encode_piece", recording)
        bpe_module.encode("ab cd, ef", model)
        assert calls == [p.encode("utf-8") for p in pretokenize("ab cd, ef")]


def dict_ranks(model):
    return {pair: r for r, pair in enumerate(model.merges)}


class TestDecode:
    def test_round_trip(self, model):
        for seed in range(10):
            text = random_text(seed + 50)
            assert decode(encode(text, model), model) == text

    def test_round_trip_nfd_text_unchanged(self, model):
        import unicodedata

        nfd = unicodedata.normalize("NFD", "Tiếng Việt")
        assert decode(encode(nfd, model), model) == nfd

    def test_partial_character_becomes_replacement(self, model):
        ids = encode("ệ", BPEModel(()))
        assert decode(ids[:2], model) == "\ufffd"
        assert decode(ids, model) == "ệ"

    @pytest.mark.parametrize("offset", [0, 1000])
    def test_unknown_id(self, model, offset):
        with pytest.raises(ValueError):
            decode([model.vocab_size + offset], model)

    def test_rejects_negative_ids(self, model):
        with pytest.raises(ValueError):
            decode([-1], model)


class TestSpecials:
    def test_specials_become_single_ids(self, model):
        specials = {"<|endoftext|>": model.vocab_size, "<|im_end|>": model.vocab_size + 1}
        ids = encode("hi<|endoftext|>yo<|im_end|>", model, specials)
        assert ids == encode("hi", model) + [model.vocab_size] + encode("yo", model) + [model.vocab_size + 1]
        assert decode(ids, model, specials) == "hi<|endoftext|>yo<|im_end|>"

    def test_without_specials_the_string_is_plain_text(self, model):
        ids = encode("a<|endoftext|>", model)
        assert all(i < model.vocab_size for i in ids)
        assert decode(ids, model) == "a<|endoftext|>"

    def test_longest_special_wins_at_the_same_position(self, model):
        v = model.vocab_size
        assert encode("<|a|><|a|>b", model, {"<|a|>": v, "<|a|><|a|>": v + 1}) == [v + 1] + encode("b", model)

    def test_specials_split_the_surrounding_pieces(self, model):
        v = model.vocab_size
        assert encode("ab<s>cd", model, {"<s>": v}) == encode("ab", model) + [v] + encode("cd", model)

    @pytest.mark.parametrize("bad", [{"<s>": 10}, {"<s>": 400, "</s>": 400}, {"": 400}])
    def test_rejects_bad_specials(self, model, bad):
        with pytest.raises(ValueError):
            encode("x", model, bad)

    @pytest.mark.parametrize("offset", [1, 76])
    def test_rejects_special_ids_inside_the_merges(self, model, offset):
        with pytest.raises(ValueError):
            encode("x", model, {"<s>": model.vocab_size - offset})  # 375 and 300 are merge tokens

    def test_does_not_mutate_specials(self, model):
        specials = {"<s>": model.vocab_size}
        encode("a<s>", model, specials)
        assert specials == {"<s>": model.vocab_size}


def test_uses_standard_library_only():
    tree = ast.parse(Path(bpe_module.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    allowed = {"__future__", "collections", "dataclasses", "heapq", "itertools", "re", "typing"}
    assert modules <= allowed, f"do not import {sorted(modules - allowed)}"
