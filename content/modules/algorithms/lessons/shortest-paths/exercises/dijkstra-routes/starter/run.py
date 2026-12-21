"""Two uses of shortest paths: routing between data centers, and Unigram tokenization as a path through a word."""

import itertools
import math

from routes import dag_shortest_paths, path_to, shortest_paths

latency_ms = {
    "hanoi": {"singapore": 38, "tokyo": 62},
    "singapore": {"tokyo": 70, "frankfurt": 160, "oregon": 165},
    "tokyo": {"oregon": 95},
    "oregon": {"virginia": 62},
    "frankfurt": {"virginia": 88},
}
dist, parent = shortest_paths(latency_ms, "hanoi")
for city in ("tokyo", "oregon", "virginia"):
    print(f"hanoi -> {city:<9} {dist[city]:4.0f} ms via {' -> '.join(path_to(parent, 'hanoi', city))}")

# A Unigram tokenizer picks the segmentation with the highest product of piece probabilities: nodes are positions
# in the word, an edge i -> j is the piece word[i:j], its weight is -log p(piece). The best split is a shortest path.
pieces = {
    "un": 0.02,
    "u": 0.01,
    "n": 0.01,
    "believ": 0.001,
    "believe": 0.004,
    "able": 0.01,
    "a": 0.03,
    "ble": 0.002,
    "b": 0.005,
    "e": 0.03,
    "lie": 0.003,
    "be": 0.01,
    "v": 0.004,
}
word = "unbelievable"
lattice = {
    str(i): {str(j): -math.log(pieces[word[i:j]]) for j in range(i + 1, len(word) + 1) if word[i:j] in pieces}
    for i in range(len(word))
}
dist, parent = dag_shortest_paths(lattice, "0")
cuts = [int(position) for position in path_to(parent, "0", str(len(word)))]
best = " ".join(word[a:b] for a, b in itertools.pairwise(cuts))
print(f"{best} (probability {math.exp(-dist[str(len(word))]):.2e})")

try:
    shortest_paths({"a": {"b": 1.0}, "b": {"c": -2.0}}, "a")
except ValueError as error:
    print(error)
