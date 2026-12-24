"""Read-only: a byte tokenizer with five special ids. `encode` never produces a special id, so text from a user, a
document or a tool, "</tool_call>" included, stays ordinary text (section 7.1, lesson 3)."""

from __future__ import annotations

from collections.abc import Sequence

PAD, IM_START, IM_END, CALL, CALL_END = 0, 1, 2, 3, 4
SPECIAL_NAMES = ("<|pad|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>")
VOCAB_SIZE = len(SPECIAL_NAMES) + 256


def encode(text: str) -> list[int]:
    """One id per UTF-8 byte."""
    return [byte + len(SPECIAL_NAMES) for byte in text.encode()]


def decode_text(ids: Sequence[int]) -> str:
    """The text of ordinary ids. ValueError for a special id or for bytes that are not valid UTF-8."""
    if any(i < len(SPECIAL_NAMES) for i in ids):
        raise ValueError("special token inside text")
    return bytes(i - len(SPECIAL_NAMES) for i in ids).decode()


def decode(ids: Sequence[int]) -> str:
    """Readable text of any ids: special ids are spelled out by name, broken UTF-8 becomes U+FFFD."""
    parts = (SPECIAL_NAMES[i].encode() if i < len(SPECIAL_NAMES) else bytes([i - len(SPECIAL_NAMES)]) for i in ids)
    return b"".join(parts).decode(errors="replace")
