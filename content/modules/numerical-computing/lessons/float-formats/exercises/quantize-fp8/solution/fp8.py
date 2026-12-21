import numpy as np

E4M3_MAX = 448.0
MIN_NORMAL_EXP = -6  # smallest normal is 2^-6; below it the spacing stays 2^-9 (subnormals)
MANTISSA_BITS = 3


def round_to_e4m3(x: np.ndarray) -> np.ndarray:
    """Round each element to the nearest FP8 E4M3 value (ties to even), saturating at ±448; NaN stays NaN."""
    x = np.asarray(x, dtype=np.float64)
    mag = np.abs(x)
    # frexp gives mag = m * 2^e with m in [0.5, 1), exactly (log2 can be one off next to a power of two).
    _, e = np.frexp(np.where(mag > 0, mag, 1.0))
    exponent = np.maximum(e.astype(np.float64) - 1, MIN_NORMAL_EXP)
    spacing = np.exp2(exponent - MANTISSA_BITS)
    rounded = np.round(np.where(np.isfinite(mag), mag, 0.0) / spacing) * spacing  # np.round: ties to even
    rounded = np.minimum(np.where(np.isinf(mag), E4M3_MAX, rounded), E4M3_MAX)
    return np.where(np.isnan(x), np.nan, np.copysign(rounded, x))


def quantize_per_tensor(w: np.ndarray) -> tuple[np.ndarray, float]:
    """(E4M3 values, scale) with one scale for the whole tensor: amax maps to 448. w ≈ q * scale."""
    amax = float(np.max(np.abs(w)))
    scale = amax / E4M3_MAX if amax > 0 else 1.0
    return round_to_e4m3(w / scale), scale


def quantize_per_channel(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(E4M3 values, scales of shape (rows, 1)) with one scale per row (output channel). w ≈ q * scales."""
    amax = np.max(np.abs(w), axis=1, keepdims=True)
    scales = np.where(amax > 0, amax / E4M3_MAX, 1.0)
    return round_to_e4m3(w / scales), scales


def relative_error(w: np.ndarray, approx: np.ndarray) -> float:
    """Frobenius norm of the error divided by the norm of w."""
    return float(np.linalg.norm(w - approx) / np.linalg.norm(w))
