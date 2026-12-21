"""Probes per operation as the table fills, and what churn does to a small table."""

import random
import string

from hashmap import HashMap

rng = random.Random(0)
words = ["".join(rng.choices(string.ascii_lowercase, k=10)) for _ in range(40_000)]

table = HashMap()
for start, stop in ((0, 1_000), (1_000, 10_000), (10_000, 40_000)):
    before = table.probes
    for word in words[start:stop]:
        table[word] = len(word)
    inserted = stop - start
    print(
        f"insert {inserted:>6}: {(table.probes - before) / inserted:.2f} probes each, size {len(table)}, "
        f"capacity {table.capacity}"
    )

before = table.probes
missing = sum(1 for word in words if word.upper() in table)
print(f"look up 40000 missing keys: {(table.probes - before) / 40_000:.2f} probes each ({missing} found)")

small = HashMap()
for i in range(100_000):
    small[f"job-{i}"] = i
    if i >= 3:
        del small[f"job-{i - 3}"]
print(f"100000 inserts and deletes, 3 live keys: capacity {small.capacity}")
