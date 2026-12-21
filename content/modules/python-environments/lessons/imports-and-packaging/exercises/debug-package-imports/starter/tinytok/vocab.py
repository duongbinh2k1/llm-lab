from tinytok import __version__

with open("tinytok/data/vocab.txt", encoding="utf-8") as handle:
    WORDS = handle.read().split()
INDEX = {word: index for index, word in enumerate(WORDS)}
print(f"tinytok {__version__}: loaded {len(WORDS)} words")

UNKNOWN = "<unk>"


def encode(text: str) -> list[int]:
    """Lower-cased words to ids; unknown words map to the id of <unk>."""
    return [INDEX.get(word, INDEX[UNKNOWN]) for word in text.lower().split()]


def decode(ids: list[int]) -> str:
    return " ".join(WORDS[i] for i in ids)


def describe() -> str:
    return f"tinytok {__version__}: {len(WORDS)} words"
