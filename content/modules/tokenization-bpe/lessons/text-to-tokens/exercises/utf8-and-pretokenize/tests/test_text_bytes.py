import ast
import random
import re
import unicodedata
from pathlib import Path

import pytest
from text_bytes import (
    bytes_to_unicode,
    char_class,
    complete_prefix_length,
    pretokenize,
    utf8_decode,
    utf8_encode,
)

VIETNAMESE = "Tiếng Việt có sáu thanh: ngang, huyền, sắc, hỏi, ngã, nặng. Người đọc đường dài."
CONSTRUCTORS = {"str", "bytes", "bytearray"}
PRIVATE_USE = "\ue000"  # never appears in the test texts; keeps the reference classes non-empty


def random_text(seed, n=200):
    rng = random.Random(seed)
    pools = [(0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x1EA0, 0x1EF9), (0x4E00, 0x4E80), (0x1F600, 0x1F64F)]
    out = []
    for _ in range(n):
        lo, hi = rng.choice(pools)
        out.append(chr(rng.randint(lo, hi)))
    return "".join(out)


def reference_pretokenize(text):
    """GPT-2's pattern with Python's `re`: \\p{L} and \\p{N} spelled out as the letters and numbers of `text`."""
    letters = "".join(sorted({c for c in text if unicodedata.category(c).startswith("L")})) or PRIVATE_USE
    numbers = "".join(sorted({c for c in text if unicodedata.category(c).startswith("N")})) or PRIVATE_USE
    L, N = re.escape(letters), re.escape(numbers)
    pattern = rf"'s|'t|'re|'ve|'m|'ll|'d| ?[{L}]+| ?[{N}]+| ?[^\s{L}{N}]+|\s+(?!\S)|\s+"
    return re.findall(pattern, text)


class TestUtf8Encode:
    @pytest.mark.parametrize(
        "ch, want",
        [("A", b"A"), ("é", b"\xc3\xa9"), ("đ", b"\xc4\x91"), ("ệ", b"\xe1\xbb\x87"), ("😀", b"\xf0\x9f\x98\x80")],
    )
    def test_single_characters(self, ch, want):
        assert utf8_encode(ch) == want

    @pytest.mark.parametrize("cp", [0x0, 0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF])
    def test_every_length_boundary(self, cp):
        assert utf8_encode(chr(cp)) == chr(cp).encode("utf-8")

    def test_random_text_matches_the_codec(self):
        for seed in range(20):
            text = random_text(seed)
            assert utf8_encode(text) == text.encode("utf-8")

    def test_returns_bytes_and_handles_empty(self):
        assert utf8_encode("") == b""
        assert isinstance(utf8_encode(VIETNAMESE), bytes)

    def test_vietnamese_byte_count(self):
        assert len(utf8_encode("Tiếng Việt")) == 14
        assert len(utf8_encode(unicodedata.normalize("NFD", "Tiếng Việt"))) == 18

    @pytest.mark.parametrize("bad", ["\ud800", "ab\udfffc"])
    def test_rejects_surrogates(self, bad):
        with pytest.raises(ValueError):
            utf8_encode(bad)

    def test_does_not_call_the_codec(self):
        import text_bytes

        assert utf8_encode("ơ") == b"\xc6\xa1"
        tree = ast.parse(Path(text_bytes.__file__).read_text(encoding="utf-8"))
        calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert not calls & {"encode", "decode"}, "write the bit manipulation yourself"
        for node in ast.walk(tree):  # str(b, "utf-8") and bytes(s, "utf-8") are the codec too
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CONSTRUCTORS:
                assert len(node.args) <= 1 and not node.keywords, "do not decode or encode with str()/bytes()"


class TestUtf8Decode:
    def test_empty_and_ascii(self):
        assert utf8_decode(b"") == "" and utf8_decode(b"abc") == "abc"

    def test_keeps_combining_marks_as_they_are(self):
        nfd = unicodedata.normalize("NFD", "Việt")
        assert utf8_decode(nfd.encode("utf-8")) == nfd != "Việt"

    def test_round_trip_random(self):
        for seed in range(20):
            text = random_text(seed + 100)
            assert utf8_decode(text.encode("utf-8")) == text

    def test_accepts_bytearray(self):
        assert utf8_decode(bytearray("Việt".encode())) == "Việt"

    @pytest.mark.parametrize(
        "data, position",
        [
            (b"ab\x80", 2),  # lone continuation byte
            (b"\xff", 0),  # can never start a sequence
            (b"x\xe1\xbb", 1),  # cut short by the end
            (b"\xe1\x41\x87", 0),  # cut short by a non-continuation byte
            (b"\xc0\x80", 0),  # overlong NUL
            (b"\xe0\x80\xaf", 0),  # overlong '/'
            (b"\xed\xa0\x80", 0),  # surrogate U+D800
            (b"ok\xf4\x90\x80\x80", 2),  # U+110000
        ],
    )
    def test_rejects_invalid_input_with_position(self, data, position):
        with pytest.raises(ValueError, match=f"position {position}"):
            utf8_decode(data)

    @pytest.mark.parametrize(
        "data, want",
        [(b"\xf4\x8f\xbf\xbf", "\U0010ffff"), (b"\xef\xbf\xbe", "\ufffe"), (b"\xef\xbf\xbf", "\uffff")]
        + [(b"\xed\x9f\xbf", "\ud7ff"), (b"\xee\x80\x80", "\ue000"), (b"\xf0\x90\x80\x80", "\U00010000")],
    )
    def test_decodes_the_edges_of_the_valid_range(self, data, want):
        assert utf8_decode(data) == want

    def test_agrees_with_the_codec_on_random_bytes(self):
        rng = random.Random(7)
        for _ in range(3000):
            data = bytes(
                rng.choice([rng.randint(0, 255), rng.randint(0x80, 0xBF), rng.randint(0xC2, 0xF4)]) for _ in range(5)
            )
            try:
                want = data.decode("utf-8")
            except UnicodeDecodeError:
                want = None
            try:
                got = utf8_decode(data)
            except ValueError:
                got = None
            assert got == want, data


class TestCompletePrefixLength:
    @pytest.mark.parametrize(
        "data, want",
        [
            (b"", 0),
            (b"abc", 3),
            ("Việt".encode(), 6),
            (b"Vi" + b"\xe1", 2),
            (b"Vi" + b"\xe1\xbb", 2),
            (b"\xf0\x9f\x98", 0),
            (b"a\xf0\x9f\x98\x80", 5),
            (b"a\x80", 2),  # invalid, not incomplete: let the decoder report it
            (b"ab\xff", 3),  # can never start a sequence: do not hold it back
            (b"ab\xf8", 3),
            (b"\x80\x80\x80\x80", 4),
        ],
    )
    def test_cases(self, data, want):
        assert complete_prefix_length(data) == want

    def test_every_cut_of_vietnamese_text(self):
        data = VIETNAMESE.encode("utf-8")
        for cut in range(len(data) + 1):
            head = data[:cut]
            k = complete_prefix_length(head)
            assert k <= cut and cut - k <= 3
            head[:k].decode("utf-8")  # the kept part is always valid
            if k < cut:
                with pytest.raises(UnicodeDecodeError):
                    head.decode("utf-8")

    def test_accepts_bytearray_and_ignores_earlier_invalid_bytes(self):
        assert complete_prefix_length(bytearray(b"\xff\xff" + "ệ".encode()[:2])) == 2


class TestBytesToUnicode:
    def test_returns_a_fresh_table(self):
        first = bytes_to_unicode()
        first[0] = "?"
        assert bytes_to_unicode()[0] == "Ā"

    def test_is_a_bijection_onto_printable_characters(self):
        table = bytes_to_unicode()
        assert sorted(table) == list(range(256))
        assert len(set(table.values())) == 256
        assert all(len(c) == 1 and c.isprintable() and not c.isspace() for c in table.values())

    def test_known_entries(self):
        table = bytes_to_unicode()
        assert table[ord(" ")] == "Ġ" and table[ord("\n")] == "Ċ" and table[0] == "Ā"
        assert table[ord("A")] == "A" and table[0xE1] == "á" and table[0xAD] == "Ń"

    def test_remaining_bytes_in_increasing_order(self):
        table = bytes_to_unicode()
        moved = [b for b in range(256) if table[b] != chr(b)]
        assert len(moved) == 68
        assert [table[b] for b in moved] == [chr(256 + n) for n in range(68)]

    def test_shows_vietnamese_as_gpt2_does(self):
        table = bytes_to_unicode()
        assert "".join(table[b] for b in " Việt".encode()) == "ĠViá»ĩt"


class TestCharClass:
    @pytest.mark.parametrize(
        "ch, want",
        [("a", "L"), ("ệ", "L"), ("中", "L"), ("7", "N"), ("٣", "N"), ("Ⅷ", "N"), (" ", "S"), ("\n", "S")]
        + [("\u00a0", "S"), ("\u0301", "O"), ("!", "O"), ("_", "O"), ("😀", "O")],
    )
    def test_classes(self, ch, want):
        assert char_class(ch) == want

    def test_agrees_with_unicode_categories(self):
        for cp in range(0x3000):
            ch = chr(cp)
            major = unicodedata.category(ch)[0]
            want = "S" if ch.isspace() else major if major in ("L", "N") else "O"
            assert char_class(ch) == want, hex(cp)

    @pytest.mark.parametrize("bad", ["", "ab", 5])
    def test_rejects_non_characters(self, bad):
        with pytest.raises(ValueError):
            char_class(bad)


class TestPretokenize:
    @pytest.mark.parametrize(
        "text, want",
        [
            ("Hello world", ["Hello", " world"]),
            ("it's 2024!", ["it", "'s", " 2024", "!"]),
            ("IT'S", ["IT", "'", "S"]),
            ("a   b", ["a", "  ", " b"]),
            ("x \n\ny", ["x", " \n", "\n", "y"]),
            ("end  ", ["end", "  "]),
            ("  lead", [" ", " lead"]),
            ("x\n y", ["x", "\n", " y"]),
            ("1.5e3", ["1", ".", "5", "e", "3"]),
            ("??!! ok", ["??!!", " ok"]),
        ],
    )
    def test_gpt2_behaviour(self, text, want):
        assert pretokenize(text) == want

    @pytest.mark.parametrize(
        "text, want",
        [
            ("we'll don't", ["we", "'ll", " don", "'t"]),
            ("abc123", ["abc", "123"]),
            ("a\tb", ["a", "\t", "b"]),
            ("x² = 4", ["x", "²", " =", " 4"]),
            ("snake_case", ["snake", "_", "case"]),
        ],
    )
    def test_contractions_digits_tabs_and_symbols(self, text, want):
        assert pretokenize(text) == want

    @pytest.mark.parametrize(
        "text, want",
        [("'twas 1990's", ["'t", "was", " 1990", "'s"]), ("\n's", ["\n", "'s"]), ("('s)", ["('", "s", ")"])],
    )
    def test_contractions_match_anywhere(self, text, want):
        assert pretokenize(text) == want

    def test_vietnamese_nfc_keeps_words_whole(self):
        assert pretokenize("Tiếng Việt") == ["Tiếng", " Việt"]

    def test_vietnamese_nfd_breaks_words_at_combining_marks(self):
        nfd = unicodedata.normalize("NFD", "Tiếng Việt")
        assert pretokenize(nfd) == ["Tie", "\u0302\u0301", "ng", " Vie", "\u0323\u0302", "t"]

    def test_matches_a_reference_regex_on_random_text(self):
        for seed in range(30):
            text = random_text(seed + 200, n=120) + " it's 'll  \n\t x"
            assert pretokenize(text) == reference_pretokenize(text)

    def test_pieces_concatenate_to_the_input(self):
        for seed in range(10):
            text = random_text(seed + 300)
            pieces = pretokenize(text)
            assert "".join(pieces) == text and all(pieces)

    def test_empty(self):
        assert pretokenize("") == []


def test_uses_standard_library_only():
    import text_bytes

    tree = ast.parse(Path(text_bytes.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "unicodedata", "dataclasses", "typing"}, f"do not import {sorted(modules)}"
