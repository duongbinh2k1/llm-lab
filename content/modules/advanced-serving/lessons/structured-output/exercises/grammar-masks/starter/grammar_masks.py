"""Token masks for a grammar with nesting: classify every token once per stack top, finish the rest at run time.

A pushdown automaton (PDA) reads characters and keeps a stack of states, bottom first, top last. A mask row has one bit
per token: token i is allowed when bit `i % 32` (the lowest bit is 0) of the 32-bit word `i // 32` is set."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import numpy.typing as npt

Stack = tuple[str, ...]
Words = npt.NDArray[np.uint32]
BITS = 32
ALL_ALLOWED = np.uint32(0xFFFFFFFF)


@dataclass(frozen=True)
class Pda:
    """`moves[state, character]` are the states that replace the top of the stack, bottom first; `()` pops it. A pair
    that is missing is an error. The text is complete when the stack is empty. From every state some text leads to the
    end, so a prefix that has not failed can always be completed."""

    start: str
    moves: Mapping[tuple[str, str], Stack]

    @property
    def states(self) -> tuple[str, ...]:
        return tuple(sorted({state for state, _ in self.moves}))


@dataclass(frozen=True)
class Vocabulary:
    """`tokens[i]` is the text of token i. Special tokens have the empty text; `eos_id` is one of them."""

    tokens: tuple[str, ...]
    eos_id: int


class Outcome(Enum):
    ACCEPT = "allowed, whatever is below the top"
    REJECT = "forbidden, whatever is below the top"
    DEPENDS = "the token pops the top and goes on: what is below decides"


@dataclass(frozen=True)
class Entry:
    """What is known about the vocabulary from the top of the stack alone."""

    accepted: Words  # one bit per token
    depends: tuple[int, ...]  # token ids still to be checked against the whole stack, increasing


def nested_lists() -> Pda:
    """Provided. A value is a string of the letters a-c or a list of values: "ab", ["a",["b"],[]]. States: V expects a
    value, Q is inside a string, F is just after "[", C is after an item of a list."""
    moves: dict[tuple[str, str], Stack] = {
        ("V", '"'): ("Q",),
        ("V", "["): ("F",),
        ("Q", '"'): (),
        ("F", '"'): ("C", "Q"),
        ("F", "["): ("C", "F"),
        ("F", "]"): (),
        ("C", ","): ("C", "V"),
        ("C", "]"): (),
    }
    return Pda("V", moves | {("Q", letter): ("Q",) for letter in "abc"})


def mask_words(vocab_size: int) -> int:
    """32-bit words in one mask row."""
    return -(-vocab_size // BITS)


def advance(pda: Pda, stack: Stack, text: str) -> Stack | None:
    """The stack after reading `text`, or None when the text is not allowed there. Nothing may follow the end: with an
    empty stack every character fails."""
    raise NotImplementedError


def classify(pda: Pda, top: str, token: str) -> Outcome:
    """What the top of the stack alone says about a token: REJECT when a character fails, DEPENDS when characters are
    left after the top and all that was pushed on it have been popped, else ACCEPT."""
    raise NotImplementedError


def pack_bits(token_ids: Sequence[int], vocab_size: int) -> Words:
    """A mask row in which exactly these tokens are allowed."""
    raise NotImplementedError


def build_entry(pda: Pda, top: str, vocab: Vocabulary) -> Entry:
    """Classify the whole vocabulary for one stack top. Special tokens are in neither group."""
    raise NotImplementedError


def fill_row(pda: Pda, stack: Stack, entries: Mapping[str, Entry], vocab: Vocabulary, row: Words) -> int:
    """Write the mask of a sequence whose automaton has this stack into `row`, in place, whatever `row` held before.
    Returns the number of tokens that were walked: only those the entry of the stack top leaves open.

    When the stack is empty the text is complete and only `eos_id` is allowed; otherwise no special token is."""
    raise NotImplementedError


def batch_masks(pda: Pda, stacks: Sequence[Stack | None], entries: Mapping[str, Entry], vocab: Vocabulary) -> Words:
    """One row per sequence, (batch, words). A sequence without a grammar has None and may use every token."""
    raise NotImplementedError


def apply_masks(logits: npt.NDArray[np.float64], rows: Words) -> npt.NDArray[np.float64]:
    """A copy of logits (batch, vocabulary) with -inf at every forbidden token. No Python loop over tokens."""
    raise NotImplementedError


class CompileCache[T]:
    """Compiled grammars under a byte limit; the least recently used ones leave first."""

    def __init__(self, max_bytes: int, size_of: Callable[[T], int]) -> None:
        self._max_bytes = max_bytes
        self._size_of = size_of
        self._items: OrderedDict[Hashable, T] = OrderedDict()  # least recently used first
        self.used_bytes = 0

    def get(self, key: Hashable, compile_grammar: Callable[[], T]) -> T:
        """The compiled grammar of this key, compiling it only when it is not in the cache. A result larger than the
        whole limit is returned without being stored, and evicts nothing. When compiling raises, the exception goes to
        the caller and the cache is as before."""
        raise NotImplementedError


def fill_time(row_s: Sequence[float], workers: int) -> float:
    """Time until all rows are filled when each row in turn goes to the worker that is free first. ValueError when
    workers < 1."""
    raise NotImplementedError


def step_time(forward_s: float, fill_s: float, sample_s: float, overlap: bool) -> float:
    """Length of one step. Sampling needs both the logits and the masks. With `overlap` the masks are filled while the
    GPU runs the forward pass, else before it."""
    raise NotImplementedError


def main() -> None:
    """Provided. How much of a small vocabulary each stack top settles by itself."""
    pda = nested_lists()
    pieces = (
        '"',
        "[",
        "]",
        ",",
        "a",
        "bc",
        '["',
        '"]',
        '",',
        '","',
        "]]",
        "],",
        '"],["',
        '"]]',
        "[[",
        "]]]",
        "[]",
        "[]]",
    )
    vocab = Vocabulary((*pieces, ""), len(pieces))
    entries = {state: build_entry(pda, state, vocab) for state in pda.states}
    for state, entry in entries.items():
        accepted = sum(int(word).bit_count() for word in entry.accepted)
        print(f"top {state}: {accepted:2d} accepted, {len(entry.depends)} depend, of {len(pieces)}")
    row = np.zeros(mask_words(len(vocab.tokens)), dtype=np.uint32)
    for text in ("", "[", '["a', '[["a', '["a"]'):
        stack = advance(pda, (pda.start,), text)
        assert stack is not None
        fill_row(pda, stack, entries, vocab, row)
        allowed = [token or "<eos>" for i, token in enumerate(vocab.tokens) if int(row[i // BITS]) >> i % BITS & 1]
        print(f"after {text!r}: {' '.join(allowed)}")


if __name__ == "__main__":
    main()
