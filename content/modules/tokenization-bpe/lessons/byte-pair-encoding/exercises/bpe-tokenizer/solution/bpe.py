"""Byte-level BPE: training with incremental pair counts, encoding by merge rank, decoding, special tokens."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass

N_BYTES = 256  # ids 0..255 are the raw bytes; merge number r creates id 256 + r
# GPT-2 style pre-tokenizer written with Python's `re`: letters, digits, other symbols (incl. "_"), whitespace.
SPLIT_PATTERN = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+")

Pair = tuple[int, int]
Word = tuple[int, ...]


@dataclass(frozen=True)
class BPEModel:
    merges: tuple[Pair, ...]  # merges[r] = (left id, right id), creating id 256 + r

    @property
    def vocab_size(self) -> int:
        return N_BYTES + len(self.merges)


def pretokenize(text: str) -> list[str]:
    """Pieces of `text` (they concatenate back to it); merges never cross a piece boundary."""
    return SPLIT_PATTERN.findall(text)


def word_counts(text: str) -> dict[Word, int]:
    """How many times each pre-tokenized piece occurs, keyed by the tuple of its UTF-8 bytes."""
    return dict(Counter(tuple(piece.encode("utf-8")) for piece in pretokenize(text)))


def count_pairs(words: dict[Word, int]) -> dict[Pair, int]:
    """Count of every adjacent pair over all words, weighted by word frequency.

    Every adjacent position counts, so (a, a) occurs twice in (a, a, a). Pairs with count 0 are absent.
    """
    counts: Counter[Pair] = Counter()
    for word, freq in words.items():
        for pair in itertools.pairwise(word):
            counts[pair] += freq
    return dict(counts)


def merge_word(word: Word, pair: Pair, new_id: int) -> Word:
    """Replace each occurrence of `pair` in `word`, scanning left to right without overlap, by `new_id`."""
    out: list[int] = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def best_pair(counts: dict[Pair, int]) -> Pair:
    """The pair with the largest count; ties go to the smallest pair (compared as tuples of ids)."""
    return min(counts, key=lambda pair: (-counts[pair], pair))


def apply_merge(
    words: dict[Word, int], counts: dict[Pair, int], index: dict[Pair, set[Word]], pair: Pair, new_id: int
) -> dict[Word, int]:
    """Merge `pair` in the words that contain it, updating `counts` and `index` in place; return the new words."""
    affected = index.pop(pair, set())
    new_words = {w: f for w, f in words.items() if w not in affected}
    for word in affected:
        freq = words[word]
        merged = merge_word(word, pair, new_id)
        for old in itertools.pairwise(word):
            counts[old] -= freq
            if counts[old] == 0:
                del counts[old]
            index.get(old, set()).discard(word)
        for new in itertools.pairwise(merged):
            counts[new] = counts.get(new, 0) + freq
            index.setdefault(new, set()).add(merged)
        new_words[merged] = new_words.get(merged, 0) + freq
    return new_words


def train_bpe(text: str, vocab_size: int) -> BPEModel:
    """Learn vocab_size - 256 merges on `text` (fewer if no adjacent pair is left).

    Each step merges the pair with the largest count (ties: the smallest pair, compared as tuples of ids) into id
    256 + step in every word. count_pairs is called once, on the initial words; afterwards the counts are updated
    incrementally from the words that contain the merged pair only.
    ValueError if vocab_size < 256.
    """
    if vocab_size < N_BYTES:
        raise ValueError(f"vocab_size must be at least {N_BYTES}, got {vocab_size}")
    words = word_counts(text)
    counts = count_pairs(words)
    index: dict[Pair, set[Word]] = {}
    for word in words:
        for pair in itertools.pairwise(word):
            index.setdefault(pair, set()).add(word)
    merges: list[Pair] = []
    while len(merges) < vocab_size - N_BYTES and counts:
        pair = best_pair(counts)
        words = apply_merge(words, counts, index, pair, N_BYTES + len(merges))
        merges.append(pair)
    return BPEModel(tuple(merges))


def token_bytes(model: BPEModel) -> list[bytes]:
    """The byte string of every id: bytes([i]) for i < 256, then the concatenation of each merge's two parts."""
    table = [bytes([i]) for i in range(N_BYTES)]
    for left, right in model.merges:
        table.append(table[left] + table[right])
    return table


def encode_piece(piece: bytes, ranks: dict[Pair, int]) -> list[int]:
    """Ids of one pre-tokenized piece: start from its bytes and, while some adjacent pair has a rank, merge every
    occurrence of the pair with the lowest rank r (left to right, into 256 + r)."""
    word: Word = tuple(piece)
    while len(word) >= 2:
        pair = min(itertools.pairwise(word), key=lambda p: ranks.get(p, len(ranks)))
        if pair not in ranks:
            break
        word = merge_word(word, pair, N_BYTES + ranks[pair])
    return list(word)


def split_specials(text: str, specials: dict[str, int]) -> list[tuple[str, int | None]]:
    """Cut text into (segment, None) for ordinary text and (special string, id) for special tokens.

    Scanning left to right, the earliest occurrence of any special string wins; at the same position the longest
    special wins. Empty ordinary segments are dropped.
    """
    if not specials:
        return [(text, None)] if text else []
    pattern = re.compile("|".join(re.escape(s) for s in sorted(specials, key=len, reverse=True)))
    parts: list[tuple[str, int | None]] = []
    start = 0
    for match in pattern.finditer(text):
        if match.start() > start:
            parts.append((text[start : match.start()], None))
        parts.append((match.group(), specials[match.group()]))
        start = match.end()
    if start < len(text):
        parts.append((text[start:], None))
    return parts


def encode(text: str, model: BPEModel, specials: dict[str, int] | None = None) -> list[int]:
    """Ids of `text`: special strings (if any) become their ids, every other segment is pre-tokenized and each
    piece encoded with encode_piece. ValueError if a special string is empty, a special id is below
    model.vocab_size, or two specials share an id."""
    specials = dict(specials or {})
    if "" in specials:
        raise ValueError("a special string cannot be empty")
    if any(i < model.vocab_size for i in specials.values()) or len(set(specials.values())) != len(specials):
        raise ValueError("special ids must be distinct and not below the vocabulary size")
    ranks = {pair: r for r, pair in enumerate(model.merges)}
    ids: list[int] = []
    for segment, special_id in split_specials(text, specials):
        if special_id is not None:
            ids.append(special_id)
            continue
        for piece in pretokenize(segment):
            ids.extend(encode_piece(piece.encode("utf-8"), ranks))
    return ids


def decode(ids: list[int], model: BPEModel, specials: dict[str, int] | None = None) -> str:
    """Text of `ids`: concatenate the bytes of the ids (a special id contributes its string's UTF-8 bytes) and
    decode with errors="replace". ValueError for an id that is neither in the vocabulary nor a special id."""
    table = token_bytes(model)
    special_bytes = {i: s.encode("utf-8") for s, i in (specials or {}).items()}
    out = bytearray()
    for i in ids:
        if 0 <= i < len(table):
            out += table[i]
        elif i in special_bytes:
            out += special_bytes[i]
        else:
            raise ValueError(f"unknown token id {i}")
    return out.decode("utf-8", errors="replace")
