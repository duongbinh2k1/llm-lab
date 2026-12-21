import math

EXPONENT_BITS = 5
FRACTION_BITS = 10
BIAS = 15


def decode_float16(bits: int) -> float:
    """The value of the FP16 number whose 16-bit pattern is `bits` (0..65535)."""
    if not 0 <= bits <= 0xFFFF:
        raise ValueError(f"an FP16 bit pattern is 16 bits wide, got {bits}")
    sign = -1.0 if bits >> 15 else 1.0
    exponent = (bits >> FRACTION_BITS) & 0x1F
    fraction = bits & 0x3FF
    if exponent == 0x1F:  # all ones: infinity or NaN
        return math.nan if fraction else sign * math.inf
    if exponent == 0:  # zero or subnormal: no hidden bit, smallest exponent
        return sign * fraction * 2.0 ** (1 - BIAS - FRACTION_BITS)
    return sign * (1 + fraction / 2**FRACTION_BITS) * 2.0 ** (exponent - BIAS)


if __name__ == "__main__":
    for pattern in (0x3C00, 0x4200, 0xC500, 0x7BFF, 0x0001, 0x8000, 0x7C00, 0x7E00):
        print(f"0x{pattern:04X} -> {decode_float16(pattern)!r}")
    # expected: 1.0, 3.0, -5.0, 65504.0, 5.960464477539063e-08, -0.0, inf, nan
