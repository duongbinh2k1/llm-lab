"""Find the largest batch size that fits in memory, then sample tokens from a distribution."""

import random
import signal
from collections import Counter

from search import first_true, lower_bound, sample_index, upper_bound


def _hung(signum: int, frame: object) -> None:
    raise TimeoutError("a binary search is still running after 5 s: does [lo, hi) shrink on every step?")


signal.signal(signal.SIGALRM, _hung)
signal.alarm(5)

MEMORY_GIB = 24.0


def fits(batch: int) -> bool:
    """A toy memory model: weights, then activations growing with the batch."""
    return 6.0 + 0.011 * batch <= MEMORY_GIB


calls = 0


def counted_fits(batch: int) -> bool:
    global calls
    calls += 1
    return fits(batch)


first_too_big = first_true(1, 4097, lambda b: not counted_fits(b))
print(f"largest batch that fits: {first_too_big - 1} ({calls} trial runs instead of {first_too_big - 1})")

lengths = [3, 7, 7, 7, 12, 20, 20, 31]
print(
    f"sequences shorter than 7: {lower_bound(lengths, 7)}, at most 20: {upper_bound(lengths, 20)}, "
    f"longer than 31: {len(lengths) - upper_bound(lengths, 31)}"
)

tokens = ["<unused>", "the", "a", "cat", "dog"]
probs = [0.0, 0.4, 0.3, 0.2, 0.1]
cumulative = [sum(probs[: i + 1]) for i in range(len(probs))]
rng = random.Random(0)
total = cumulative[-1]  # 0.9999999999999999, not 1.0: floating point
draws = Counter(tokens[sample_index(cumulative, rng.random() * total)] for _ in range(100_000))
grid = Counter(tokens[sample_index(cumulative, k / 10 * total)] for k in range(10))
print("100000 random draws:", {t: draws[t] for t in tokens})
print("u = 0.0, 0.1, ..., 0.9:", {t: grid[t] for t in tokens})
