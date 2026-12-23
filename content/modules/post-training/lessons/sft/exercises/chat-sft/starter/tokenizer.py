"""Read-only: a character tokenizer with four special ids. `encode` never produces a special id, so text that a user
types, "<|im_end|>" included, stays ordinary text (section 7.1, lesson 3)."""

from __future__ import annotations

from collections.abc import Sequence

PAD, BOS, IM_START, IM_END = 0, 1, 2, 3
SPECIAL_NAMES = ("<|pad|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>")
ALPHABET = "\n abcdefghijklmnopqrstuvwxyz0123456789+-*/=.,:?!()<>|_"
VOCAB_SIZE = len(SPECIAL_NAMES) + len(ALPHABET)

_ID_OF = {char: i + len(SPECIAL_NAMES) for i, char in enumerate(ALPHABET)}


def encode(text: str) -> list[int]:
    """One id per character. ValueError for a character outside ALPHABET."""
    unknown = sorted(set(text) - _ID_OF.keys())
    if unknown:
        raise ValueError(f"characters outside the alphabet: {unknown}")
    return [_ID_OF[char] for char in text]


def decode(ids: Sequence[int]) -> str:
    """The text of ids; special ids are spelled out by name."""
    names = SPECIAL_NAMES + tuple(ALPHABET)
    return "".join(names[i] for i in ids)
