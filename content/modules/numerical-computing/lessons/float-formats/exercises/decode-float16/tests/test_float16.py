import ast
import math
from pathlib import Path

import float16
import numpy as np
import pytest
from float16 import decode_float16

ALL_PATTERNS = np.arange(0x10000, dtype=np.uint16)
with np.errstate(invalid="ignore"):  # NaN patterns: NumPy warns when widening them
    REFERENCE = ALL_PATTERNS.view(np.float16).astype(np.float64)


def describe(bits):
    return f"0x{bits:04X} (sign {bits >> 15}, exponent {(bits >> 10) & 0x1F:05b}, fraction {bits & 0x3FF:010b})"


@pytest.mark.parametrize(
    ("bits", "expected"),
    [(0x3C00, 1.0), (0x4200, 3.0), (0xC500, -5.0), (0x3555, 0.333251953125), (0x7BFF, 65504.0)],
)
def test_normal_numbers(bits, expected):
    got = decode_float16(bits)
    assert got == expected, f"{describe(bits)} should be {expected!r}, got {got!r}"


def test_smallest_normal_and_subnormals():
    for bits, expected in ((0x0400, 2.0**-14), (0x0001, 2.0**-24), (0x03FF, 1023 * 2.0**-24), (0x8001, -(2.0**-24))):
        got = decode_float16(bits)
        assert got == expected, f"{describe(bits)} is subnormal-range: expected {expected!r}, got {got!r}"


def test_signed_zeros():
    assert decode_float16(0x0000) == 0.0 and math.copysign(1.0, decode_float16(0x0000)) == 1.0, "0x0000 is +0.0"
    negative = decode_float16(0x8000)
    assert negative == 0.0 and math.copysign(1.0, negative) == -1.0, f"0x8000 must be -0.0 (sign kept), got {negative!r}"


def test_infinities_and_nan():
    assert decode_float16(0x7C00) == math.inf, f"0x7C00 is +inf, got {decode_float16(0x7C00)!r}"
    assert decode_float16(0xFC00) == -math.inf, f"0xFC00 is -inf, got {decode_float16(0xFC00)!r}"
    for bits in (0x7C01, 0x7E00, 0xFFFF):
        assert math.isnan(decode_float16(bits)), f"{describe(bits)} has an all-ones exponent and a nonzero fraction: NaN"


def test_every_pattern_matches_numpy():
    wrong = []
    for bits, expected in zip(ALL_PATTERNS.tolist(), REFERENCE.tolist()):
        got = decode_float16(bits)
        same = (math.isnan(got) and math.isnan(expected)) or (
            got == expected and math.copysign(1.0, got) == math.copysign(1.0, expected)
        )
        if not same:
            wrong.append(f"{describe(bits)}: expected {expected!r}, got {got!r}")
    assert not wrong, f"{len(wrong)} of 65536 patterns are wrong, e.g.\n" + "\n".join(wrong[:5])


def test_returns_python_floats():
    assert type(decode_float16(0x3C00)) is float, "return a Python float, not an int or a NumPy scalar"


@pytest.mark.parametrize("bits", [-1, 0x10000])
def test_rejects_patterns_wider_than_16_bits(bits):
    with pytest.raises(ValueError):
        decode_float16(bits)


def test_decodes_by_hand_using_only_math():
    tree = ast.parse(Path(float16.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    extra = imported - {"math"}
    assert not extra, f"decode the bits yourself: float16.py may import only math, found {sorted(extra)}"
