"""Byte-level BPE: training with incremental pair counts, encoding by merge rank, decoding, special tokens."""

from __future__ import annotations

import itertools  # noqa: F401  # used by count_pairs and train_bpe
import re
from collections import Counter  # noqa: F401  # used by word_counts and count_pairs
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
    raise NotImplementedError


def count_pairs(words: dict[Word, int]) -> dict[Pair, int]:
    """Count of every adjacent pair over all words, weighted by word frequency.

    Every adjacent position counts, so (a, a) occurs twice in (a, a, a). Pairs with count 0 are absent.
    """
    raise NotImplementedError


def merge_word(word: Word, pair: Pair, new_id: int) -> Word:
    """Replace each occurrence of `pair` in `word`, scanning left to right without overlap, by `new_id`."""
    raise NotImplementedError


def train_bpe(text: str, vocab_size: int) -> BPEModel:
    """Learn vocab_size - 256 merges on `text` (fewer if no adjacent pair is left).

    Each step merges the pair with the largest count (ties: the smallest pair, compared as tuples of ids) into id
    256 + step in every word. count_pairs is called once, on the initial words; afterwards the counts are updated
    incrementally from the words that contain the merged pair only.
    ValueError if vocab_size < 256.
    """
    raise NotImplementedError


def token_bytes(model: BPEModel) -> list[bytes]:
    """The byte string of every id: bytes([i]) for i < 256, then the concatenation of each merge's two parts."""
    raise NotImplementedError


def encode_piece(piece: bytes, ranks: dict[Pair, int]) -> list[int]:
    """Ids of one pre-tokenized piece: start from its bytes and, while some adjacent pair has a rank, merge every
    occurrence of the pair with the lowest rank r (left to right, into 256 + r)."""
    raise NotImplementedError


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
    raise NotImplementedError


def decode(ids: list[int], model: BPEModel, specials: dict[str, int] | None = None) -> str:
    """Text of `ids`: concatenate the bytes of the ids (a special id contributes its string's UTF-8 bytes) and
    decode with errors="replace". ValueError for an id that is neither in the vocabulary nor a special id."""
    raise NotImplementedError
