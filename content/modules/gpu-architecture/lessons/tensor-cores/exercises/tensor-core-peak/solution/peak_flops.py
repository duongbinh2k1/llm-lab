"""Peak FLOP/s from SM count and clock, datasheet figures read backwards, TF32 rounding, and the cost of tiles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

TF32_DROPPED_BITS = 13  # FP32 stores 23 mantissa bits, TF32 stores 10
EXPONENT_MASK = np.uint32(0x7F80_0000)

FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Rate:
    """FLOP one SM finishes per clock on dense matrices, and the clock in Hz that the peak assumes."""

    flop_per_clock: int
    clock_hz: float


@dataclass(frozen=True)
class GpuSpec:
    """A GPU as its peak formulas see it. `rates` maps a data type name to its `Rate`; `bandwidth` is in byte/s."""

    name: str
    num_sms: int
    rates: Mapping[str, Rate]
    bandwidth: float


H100_SXM = GpuSpec(
    "H100 SXM 80 GB",
    132,
    {
        "fp32": Rate(256, 1.980e9),
        "tf32": Rate(2048, 1.830e9),
        "bf16": Rate(4096, 1.830e9),
        "fp8": Rate(8192, 1.830e9),
    },
    3.35e12,
)
RTX_5060_TI = GpuSpec(
    "RTX 5060 Ti 16 GB",
    36,
    {
        "fp32": Rate(256, 2.572e9),
        "tf32": Rate(256, 2.572e9),
        "bf16": Rate(512, 2.572e9),
        "fp8": Rate(1024, 2.572e9),
    },
    448e9,
)


def _rate(spec: GpuSpec, dtype: str) -> Rate:
    if dtype not in spec.rates:
        raise ValueError(f"{spec.name} has no rate for {dtype!r}")
    return spec.rates[dtype]


def peak_flops(spec: GpuSpec, dtype: str, clock_hz: float | None = None) -> float:
    """Dense peak in FLOP/s, at the clock of the rate or at `clock_hz` when one is given."""
    rate = _rate(spec, dtype)
    clock = rate.clock_hz if clock_hz is None else clock_hz
    if clock <= 0:
        raise ValueError("clock_hz must be positive")
    return spec.num_sms * rate.flop_per_clock * clock


def machine_balance(spec: GpuSpec, dtype: str) -> float:
    """R = F / W in FLOP/byte."""
    return peak_flops(spec, dtype) / spec.bandwidth


def flop_per_clock(printed_flops: float, num_sms: int, clock_hz: float, with_sparsity: bool = False) -> float:
    """Dense FLOP per clock per SM behind a printed peak; a "with sparsity" figure counts twice the dense work."""
    if printed_flops <= 0 or num_sms < 1 or clock_hz <= 0:
        raise ValueError("printed_flops, num_sms and clock_hz must be positive")
    dense = printed_flops / 2 if with_sparsity else printed_flops
    return dense / (num_sms * clock_hz)


def share_of_peak(flop: float, seconds: float, spec: GpuSpec, dtype: str, clock_hz: float | None = None) -> float:
    """Measured FLOP/s over the peak, at the rated clock or at the clock seen during the measurement."""
    if flop < 0 or seconds <= 0:
        raise ValueError("flop must not be negative and seconds must be positive")
    return flop / seconds / peak_flops(spec, dtype, clock_hz)


def round_to_tf32(x: npt.ArrayLike) -> FloatArray:
    """FP32 values rounded to the nearest TF32 value, ties to the even mantissa, stored as FP32.

    Values that round past the largest TF32 number become infinite; zeros keep their sign, infinities and NaN stay.
    """
    bits = np.array(x, dtype=np.float32).view(np.uint32)
    odd = (bits >> np.uint32(TF32_DROPPED_BITS)) & np.uint32(1)
    just_below_half = np.uint32((1 << (TF32_DROPPED_BITS - 1)) - 1)
    kept_bits = ~np.uint32((1 << TF32_DROPPED_BITS) - 1)
    rounded = (bits + just_below_half + odd) & kept_bits
    is_finite = (bits & EXPONENT_MASK) != EXPONENT_MASK
    return np.where(is_finite, rounded, bits).astype(np.uint32).view(np.float32)


def matmul_flops(m: int, k: int, n: int) -> int:
    """2 m k n, the FLOP of an (m, k) by (k, n) product."""
    if min(m, k, n) < 1:
        raise ValueError("matrix sizes must be positive")
    return 2 * m * k * n


def tiled_matmul_flops(m: int, k: int, n: int, tile: tuple[int, int, int]) -> int:
    """FLOP spent when each dimension is padded with zeros up to a multiple of its tile size."""
    if min(m, k, n) < 1 or min(tile) < 1:
        raise ValueError("matrix and tile sizes must be positive")
    rows, inner, columns = (-(-size // step) * step for size, step in zip((m, k, n), tile, strict=True))
    return matmul_flops(rows, inner, columns)


def main() -> None:
    """The peak table of the lesson, a marketing figure decoded, and the padding of a 4 097-wide product."""
    for spec in (H100_SXM, RTX_5060_TI):
        for dtype in spec.rates:
            peak, balance = peak_flops(spec, dtype) / 1e12, machine_balance(spec, dtype)
            print(f"{spec.name:18s} {dtype}: {peak:7.1f} TFLOP/s, {balance:6.1f} FLOP/byte")
    print("759 'AI TOPS':", round(flop_per_clock(759e12, 36, 2.572e9, with_sparsity=True)), "dense FLOP/clock/SM")
    print(
        "4097 padded to 64:",
        round(tiled_matmul_flops(4097, 4097, 4097, (64, 64, 64)) / matmul_flops(4097, 4097, 4097), 3),
    )
    print("1/3 as TF32:", float(round_to_tf32([1 / 3])[0]))


if __name__ == "__main__":
    main()
