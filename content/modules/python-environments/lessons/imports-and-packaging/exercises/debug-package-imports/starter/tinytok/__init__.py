"""tinytok: a toy word-level tokenizer."""

from tinytok.vocab import decode, describe, encode
from tinytok._version import __version__

__all__ = ["__version__", "decode", "describe", "encode"]
