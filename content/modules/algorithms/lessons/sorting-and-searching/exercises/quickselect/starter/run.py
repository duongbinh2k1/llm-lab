"""Latency percentiles of a simulated server, and what selecting costs compared with sorting."""

import random

from counted import Counted
from selection import percentile, select

rng = random.Random(0)
latencies_ms = [rng.lognormvariate(3.0, 0.5) for _ in range(200_000)]
latencies_ms += [rng.uniform(500, 2000) for _ in range(300)]  # a few requests hit a slow path
for q in (50, 90, 99, 99.9):
    print(f"p{q:<5} {percentile(latencies_ms, q):8.1f} ms")

for name, data in (
    ("random", [rng.random() for _ in range(20_000)]),
    ("sorted", sorted(rng.random() for _ in range(20_000))),
    ("all equal", [1.0] * 20_000),
):
    values = [Counted(x) for x in data]
    Counted.comparisons = 0
    select(values, len(values) // 2, random.Random(1))
    selecting = Counted.comparisons
    Counted.comparisons = 0
    sorted(values)
    print(
        f"median of 20000 {name:<9}: select {selecting / 20_000:5.2f} comparisons per item, "
        f"sorted() {Counted.comparisons / 20_000:5.2f}"
    )
