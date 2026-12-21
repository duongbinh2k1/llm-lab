import math

import numpy as np


def total(values: np.ndarray) -> np.float32:
    """The sum of a 1-D float32 array, accumulated in float32 with Kahan compensation."""
    acc = np.float32(0)
    lost = np.float32(0)  # what rounding dropped from the last addition
    for x in values:
        y = x - lost
        t = acc + y
        lost = (t - acc) - y
        acc = t
    return acc


if __name__ == "__main__":
    losses = np.full(1_000_000, 0.1, dtype=np.float32)
    exact = math.fsum(losses.astype(np.float64))
    got = total(losses)
    print(f"total = {got!r}")
    print(f"exact = {exact!r}")
    print(f"relative error = {abs(float(got) - exact) / exact:.2e}   (needs to be below 1e-06)")
