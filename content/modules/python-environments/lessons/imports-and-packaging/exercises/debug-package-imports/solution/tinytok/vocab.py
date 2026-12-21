from functools import cache
from importlib.resources import files

from tinytok._version import __version__

UNKNOWN = "<unk>"


@cache
def _words() -> tuple[str, ...]:
    """The vocabulary, read on first use from the file shipped inside the package."""
    return tuple(files("tinytok").joinpath("data/vocab.txt").read_text(encoding="utf-8").split())


@cache
def _index() -> dict[str, int]:
    return {word: index for index, word in enumerate(_words())}


def encode(text: str) -> list[int]:
    """Lower-cased words to ids; unknown words map to the id of <unk>."""
    index = _index()
    return [index.get(word, index[UNKNOWN]) for word in text.lower().split()]


def decode(ids: list[int]) -> str:
    words = _words()
    return " ".join(words[i] for i in ids)


def describe() -> str:
    return f"tinytok {__version__}: {len(_words())} words"
