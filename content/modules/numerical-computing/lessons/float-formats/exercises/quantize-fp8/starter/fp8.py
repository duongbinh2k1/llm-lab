import numpy as np

E4M3_MAX = 448.0


def round_to_e4m3(x: np.ndarray) -> np.ndarray:
    """Round each element to the nearest FP8 E4M3 value (ties to even), saturating at ±448; NaN stays NaN."""
    x = np.asarray(x, dtype=np.float64)
    return x.copy()  # TODO: this keeps full precision; round to the E4M3 grid instead


def quantize_per_tensor(w: np.ndarray) -> tuple[np.ndarray, float]:
    """(E4M3 values, scale) with one scale for the whole tensor: amax maps to 448. w ≈ q * scale."""
    raise NotImplementedError  # TODO


def quantize_per_channel(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(E4M3 values, scales of shape (rows, 1)) with one scale per row (output channel). w ≈ q * scales."""
    raise NotImplementedError  # TODO


def relative_error(w: np.ndarray, approx: np.ndarray) -> float:
    """Frobenius norm of the error divided by the norm of w."""
    return float(np.linalg.norm(w - approx) / np.linalg.norm(w))


if __name__ == "__main__":
    print(round_to_e4m3(np.array([0.1, 0.3, 1.0625, 17.0, 300.0, 1000.0])))
    # expected: [0.1015625 0.3125 1. 16. 288. 448.]
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 256)) * 0.02
    q, scale = quantize_per_tensor(w)
    print("per-tensor relative error:", relative_error(w, q * scale))  # about 0.026
