"""Pick 8 padding buckets for a skewed length distribution and compare with common rules of thumb."""

import random

from buckets import best_boundaries, padded_tokens

rng = random.Random(0)
MAX_LEN = 2048
lengths = [min(MAX_LEN, int(rng.lognormvariate(5.5, 0.8)) + 1) for _ in range(100_000)]
real = sum(lengths)


def quantile_boundaries(k: int) -> list[int]:
    ordered = sorted(lengths)
    cuts = {ordered[min(len(ordered) - 1, (len(ordered) * (i + 1)) // k)] for i in range(k)}
    return sorted(cuts | {MAX_LEN})


candidates = {
    "one bucket": [MAX_LEN],
    "powers of two": [64, 128, 256, 512, 1024, 2048],
    "8 quantiles": quantile_boundaries(8),
    "8 chosen by DP": best_boundaries(lengths, 8),
}
print(f"{len(lengths)} sequences, {real} real tokens")
for name, boundaries in candidates.items():
    tokens = padded_tokens(lengths, boundaries)
    print(f"  {name:<15} {tokens / real:5.2f}x tokens  {boundaries}")
