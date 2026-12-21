import math

EXPONENT_BITS = 5
FRACTION_BITS = 10
BIAS = 15


def decode_float16(bits: int) -> float:
    """The value of the FP16 number whose 16-bit pattern is `bits` (0..65535)."""
    sign = bits >> 15
    exponent = (bits >> FRACTION_BITS) & 0x1F
    fraction = bits & 0x3FF
    # TODO: validate `bits`, then handle each case: exponent all ones (inf / NaN), exponent zero
    # (zero / subnormal) and normal numbers. Keep the sign, including for zero (math.inf, math.nan and
    # math.copysign help).
    return 0.0


if __name__ == "__main__":
    for pattern in (0x3C00, 0x4200, 0xC500, 0x7BFF, 0x0001, 0x8000, 0x7C00, 0x7E00):
        print(f"0x{pattern:04X} -> {decode_float16(pattern)!r}")
    # expected: 1.0, 3.0, -5.0, 65504.0, 5.960464477539063e-08, -0.0, inf, nan
