"""UTF-8 by hand, the GPT-2 byte-to-character table, and GPT-2 style pre-tokenization without the `regex` package."""

from __future__ import annotations

import unicodedata

MAX_CODE_POINT = 0x10FFFF
SURROGATES = range(0xD800, 0xE000)
CONTINUATION_MASK, CONTINUATION_TAG = 0xC0, 0x80  # continuation bytes look like 10xxxxxx
PAYLOAD_BITS, PAYLOAD_MASK = 6, 0x3F  # each continuation byte carries 6 bits of the code point
# (first code point needing this many bytes, prefix bits of the lead byte, number of payload bits in the lead byte)
UTF8_FORMS = ((0x0, 0x00, 7), (0x80, 0xC0, 5), (0x800, 0xE0, 4), (0x10000, 0xF0, 3))
CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")  # tried in this order, case-sensitive, as in GPT-2


def is_continuation(byte: int) -> bool:
    """True for bytes of the form 10xxxxxx."""
    return byte & CONTINUATION_MASK == CONTINUATION_TAG


def sequence_length(lead: int) -> int:
    """Length of the UTF-8 sequence announced by a lead byte, or 0 if the byte cannot start a sequence."""
    if lead < 0x80:
        return 1
    if 0xC0 <= lead < 0xE0:
        return 2
    if 0xE0 <= lead < 0xF0:
        return 3
    if 0xF0 <= lead < 0xF8:
        return 4
    return 0


def utf8_encode(text: str) -> bytes:
    """UTF-8 bytes of `text`, built from the code points with bit operations (no str.encode, codecs or
    bytes(text, "utf-8")).

    A code point below 0x80 is one byte; below 0x800 two (110xxxxx 10xxxxxx); below 0x10000 three
    (1110xxxx 10xxxxxx 10xxxxxx); otherwise four (11110xxx then three continuation bytes).
    ValueError for a surrogate code point (U+D800..U+DFFF), which has no UTF-8 encoding.
    """
    out = bytearray()
    for position, ch in enumerate(text):
        cp = ord(ch)
        if cp in SURROGATES:
            raise ValueError(f"surrogate U+{cp:04X} at position {position} cannot be encoded")
        n = next(n for n in (4, 3, 2, 1) if cp >= UTF8_FORMS[n - 1][0])
        _, prefix, _ = UTF8_FORMS[n - 1]
        tail = [CONTINUATION_TAG | ((cp >> (PAYLOAD_BITS * k)) & PAYLOAD_MASK) for k in range(n - 2, -1, -1)]
        out.append(prefix | (cp >> (PAYLOAD_BITS * (n - 1))))
        out.extend(tail)
    return bytes(out)


def utf8_decode(data: bytes) -> str:
    """Strict UTF-8 decoding by hand (no bytes.decode, codecs or str(data, "utf-8")).

    ValueError, with the message containing f"position {i}" where i is the index of the lead byte of the bad
    sequence, for: a byte that cannot start a sequence (a continuation byte or 0xF8..0xFF), a sequence cut short by
    the end of the data or by a byte that is not a continuation byte, an overlong form (a code point that fits in
    fewer bytes, e.g. C0 80), a surrogate, or a code point above U+10FFFF.
    """
    data = bytes(data)
    chars: list[str] = []
    i = 0
    while i < len(data):
        n = sequence_length(data[i])
        if n == 0:
            raise ValueError(f"byte 0x{data[i]:02X} at position {i} cannot start a UTF-8 sequence")
        body = data[i + 1 : i + n]
        if len(body) < n - 1 or not all(is_continuation(b) for b in body):
            raise ValueError(f"truncated UTF-8 sequence at position {i}")
        minimum, _, bits = UTF8_FORMS[n - 1]
        cp = data[i] & ((1 << bits) - 1)
        for b in body:
            cp = (cp << PAYLOAD_BITS) | (b & PAYLOAD_MASK)
        if cp < minimum or cp in SURROGATES or cp > MAX_CODE_POINT:
            raise ValueError(f"invalid code point U+{cp:04X} (overlong, surrogate or too large) at position {i}")
        chars.append(chr(cp))
        i += n
    return "".join(chars)


def complete_prefix_length(data: bytes) -> int:
    """Number of leading bytes of `data` that can be decoded now without cutting a character.

    If the data ends inside a multi-byte sequence (its last lead byte, among the last three bytes, announces more
    bytes than remain and every byte after it is a continuation byte), return the index of that lead byte so the
    caller can hold the tail back until more bytes arrive. Otherwise return len(data); invalid bytes are left for
    the decoder to report.
    """
    data = bytes(data)
    for back in range(1, min(3, len(data)) + 1):
        start = len(data) - back
        if is_continuation(data[start]):
            continue
        n = sequence_length(data[start])
        return start if n > back else len(data)
    return len(data)


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's table from each byte value 0..255 to one printable character.

    Bytes in '!'..'~', '¡'..'¬' and '®'..'ÿ' (as code points 33..126, 161..172, 174..255) map to the character with
    the same code point; the remaining 68 bytes, in increasing order, map to chr(256), chr(257), ... So the space
    0x20 becomes 'Ġ' (U+0120) and the newline 0x0A becomes 'Ċ' (U+010A).
    """
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    table = {b: chr(b) for b in printable}
    extra = (b for b in range(256) if b not in table)
    for n, b in enumerate(extra):
        table[b] = chr(256 + n)
    return dict(sorted(table.items()))


def char_class(ch: str) -> str:
    """'S' if ch.isspace(), 'L' if its Unicode category starts with 'L', 'N' if it starts with 'N', else 'O'.

    ValueError unless `ch` is exactly one character.
    """
    if not isinstance(ch, str) or len(ch) != 1:
        raise ValueError(f"need exactly one character, got {ch!r}")
    if ch.isspace():
        return "S"
    category = unicodedata.category(ch)[0]
    return category if category in "LN" else "O"


def run_end(text: str, start: int, cls: str) -> int:
    """First index at or after `start` whose character is not of class `cls`."""
    end = start
    while end < len(text) and char_class(text[end]) == cls:
        end += 1
    return end


def match_at(text: str, i: int) -> int:
    """End of the GPT-2 pre-tokenizer match starting at i (alternatives tried in the regex's order)."""
    for contraction in CONTRACTIONS:
        if text.startswith(contraction, i):
            return i + len(contraction)
    body = i + 1 if text[i] == " " and i + 1 < len(text) else i  # the optional leading space " ?"
    cls = char_class(text[body])
    if cls != "S":
        return run_end(text, body, cls)  # ' ?\p{L}+', ' ?\p{N}+' or ' ?[^\s\p{L}\p{N}]+'
    end = run_end(text, i, "S")
    if end < len(text) and end - i >= 2:
        return end - 1  # \s+(?!\S): leave the last space to start the next word
    return end


def pretokenize(text: str) -> list[str]:
    """Split text exactly as GPT-2's pattern  's|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+

    with \\p{L}, \\p{N} and \\s given by char_class. At each position the alternatives are tried in that order and
    the first that matches wins; ' ?' is one optional ASCII space. The pieces concatenate back to `text`.
    """
    pieces: list[str] = []
    i = 0
    while i < len(text):
        end = match_at(text, i)
        pieces.append(text[i:end])
        i = end
    return pieces
