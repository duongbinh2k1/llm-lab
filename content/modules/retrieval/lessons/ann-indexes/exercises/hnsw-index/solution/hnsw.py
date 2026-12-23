"""Random projections, random-hyperplane LSH and an HNSW index, with every distance computation counted.

Vectors are rows. Distances are squared Euclidean; for unit vectors they rank like cosine similarity.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bytes = NDArray[np.uint8]

ID_BYTES = 4  # a neighbour id, or the length of a neighbour list
FLOAT_BYTES = 4  # one stored FP32 coordinate
LABEL_BYTES = 8  # the external label hnswlib keeps next to each vector


# ------------------------------------------------------------------------------------------------ provided
@dataclass(frozen=True)
class Neighbors:
    """Search result, nearest first; equal distances are ordered by id."""

    ids: Ints
    distances: Floats


class VectorStore:
    """Append-only vectors that count how many distances were computed."""

    def __init__(self, dim: int) -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.n_distances = 0
        self._data: Floats = np.empty((16, dim))
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def append(self, vector: Floats) -> int:
        """Copy one vector in and return its id: 0, 1, 2, ..."""
        if self._size == len(self._data):
            self._data = np.concatenate([self._data, np.empty_like(self._data)])
        self._data[self._size] = vector
        self._size += 1
        return self._size - 1

    def vector(self, node: int) -> Floats:
        """A copy of one stored vector."""
        return np.array(self._data[node])

    def distances(self, query: Floats, ids: Sequence[int]) -> list[float]:
        """Squared distances from `query` to the vectors `ids`, in that order; adds len(ids) to `n_distances`."""
        self.n_distances += len(ids)
        diff = self._data[list(ids)] - query
        return [float(v) for v in np.einsum("ij,ij->i", diff, diff)]


Candidate = tuple[float, int]  # (distance to the base point, id): sorts by distance, then by id
Selector = Callable[[VectorStore, list[Candidate], int], list[int]]


def _check_matrix(x: Floats, name: str) -> None:
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")


def _check_vector(vector: Floats, dim: int) -> None:
    if vector.shape != (dim,) or not np.isfinite(vector).all():
        raise ValueError(f"expected a finite vector of shape ({dim},)")


def exact_search(vectors: Floats, query: Floats, k: int) -> Neighbors:
    """The k nearest rows of `vectors`, equal distances by smaller id. ValueError unless 1 <= k <= len(vectors)."""
    _check_matrix(vectors, "vectors")
    if not 1 <= k <= len(vectors):
        raise ValueError("k must be in [1, number of vectors]")
    distances = ((vectors - query) ** 2).sum(axis=1)
    ids = np.argsort(distances, kind="stable")[:k]
    return Neighbors(ids.astype(np.int64), distances[ids])


def select_nearest(store: VectorStore, candidates: list[Candidate], m: int) -> list[int]:
    """The ids of the m smallest candidates, in increasing (distance, id) order (algorithm 3 of the paper)."""
    return [node for _, node in sorted(candidates)[:m]]


# ------------------------------------------------------------------------------------------------ recall
def recall_at_k(found: Ints, truth: Ints) -> float:
    """Mean over rows of |found_i ∩ truth_i| / k', where k' is the number of columns of `truth`.

    An id repeated in a row of `found` counts once. `found` may have a different number of columns.
    ValueError unless both are 2-D with the same, positive number of rows and `truth` has at least one column.
    """
    if found.ndim != 2 or truth.ndim != 2 or len(found) != len(truth) or truth.size == 0:
        raise ValueError("found and truth must be 2-D with one row per query")
    hits = [len(set(f.tolist()) & set(t.tolist())) for f, t in zip(found, truth, strict=True)]
    return sum(hits) / truth.size


# ------------------------------------------------------------------------------------------------ random projection
def jl_dimension(n_points: int, epsilon: float, delta: float) -> int:
    """Smallest integer k with n(n-1) * exp(-(k/2) * (eps^2/2 - eps^3/3)) <= delta.

    With that k, all n(n-1)/2 pairwise squared distances are kept within 1 +- eps with probability >= 1 - delta.
    ValueError unless n_points >= 2, 0 < epsilon < 1 and 0 < delta < 1.
    """
    if n_points < 2 or not 0 < epsilon < 1 or not 0 < delta < 1:
        raise ValueError("need n_points >= 2 and epsilon, delta in (0, 1)")
    rate = epsilon**2 / 2 - epsilon**3 / 3
    return math.ceil(2 * math.log(n_points * (n_points - 1) / delta) / rate)


def random_projection(x: Floats, k: int, rng: np.random.Generator) -> Floats:
    """x @ R / sqrt(k) with R = rng.standard_normal((d, k)): squared lengths are kept in expectation.

    ValueError unless x is a non-empty 2-D array and k >= 1.
    """
    _check_matrix(x, "x")
    if k < 1:
        raise ValueError("k must be positive")
    projection = rng.standard_normal((x.shape[1], k))
    return np.asarray(x @ projection / math.sqrt(k))


# ------------------------------------------------------------------------------------------------ hyperplane LSH
def hyperplane_signatures(x: Floats, planes: Floats) -> Bytes:
    """One bit per plane: 1 where x_i . plane_j >= 0, packed with np.packbits (rows of ceil(b / 8) bytes).

    ValueError unless x and planes are non-empty 2-D arrays with the same number of columns.
    """
    _check_matrix(x, "x")
    _check_matrix(planes, "planes")
    if x.shape[1] != planes.shape[1]:
        raise ValueError("x and planes must have the same dimension")
    return np.packbits(x @ planes.T >= 0, axis=1)


def hamming_distances(signature: Bytes, signatures: Bytes) -> Ints:
    """Number of differing bits between one packed signature (1-D) and each row of `signatures` (2-D).

    ValueError unless a row of `signatures` has as many bytes as `signature`.
    """
    if signature.ndim != 1 or signatures.ndim != 2 or signatures.shape[1] != len(signature):
        raise ValueError("signature must have as many bytes as a row of signatures")
    return np.bitwise_count(signature ^ signatures).sum(axis=1, dtype=np.int64)


def estimate_cosine(hamming: Ints, n_bits: int) -> Floats:
    """cos(pi * h / n_bits): the cosine whose expected Hamming distance is h. ValueError unless n_bits >= 1
    and 0 <= h <= n_bits."""
    if n_bits < 1 or (hamming < 0).any() or (hamming > n_bits).any():
        raise ValueError("Hamming distances must be in [0, n_bits]")
    return np.asarray(np.cos(np.pi * hamming / n_bits))


def lsh_search(
    vectors: Floats, signatures: Bytes, planes: Floats, query: Floats, k: int, n_candidates: int
) -> Neighbors:
    """Scan signatures, keep the `n_candidates` smallest Hamming distances (ties: smaller id), re-rank them exactly.

    ValueError unless 1 <= k <= n_candidates <= len(vectors).
    """
    if not 1 <= k <= n_candidates <= len(vectors):
        raise ValueError("need 1 <= k <= n_candidates <= number of vectors")
    signature = hyperplane_signatures(query[None, :], planes)[0]
    candidates = np.sort(np.argsort(hamming_distances(signature, signatures), kind="stable")[:n_candidates])
    best = exact_search(vectors[candidates], query, k)
    return Neighbors(candidates[best.ids].astype(np.int64), best.distances)


# ------------------------------------------------------------------------------------------------ HNSW
def sample_level(rng: np.random.Generator, level_scale: float) -> int:
    """floor(-ln(1 - u) * level_scale) with u = rng.random(), one draw. (1 - u is in (0, 1], so the log is finite.)"""
    return math.floor(-math.log(1.0 - rng.random()) * level_scale)


def select_diverse(store: VectorStore, candidates: list[Candidate], m: int) -> list[int]:
    """The selection heuristic (algorithm 4, no extension, no pruned connections kept).

    Go through the candidates in increasing (distance, id) order. Keep one unless an already kept neighbour is
    strictly closer to it than the base point is. Stop at m kept. Fewer than m may be returned.
    """
    kept: list[int] = []
    remaining = sorted(candidates)
    while remaining and len(kept) < m:
        _, node = remaining[0]
        kept.append(node)
        rest = remaining[1:]
        to_node = store.distances(store.vector(node), [other for _, other in rest])
        remaining = [c for c, d in zip(rest, to_node, strict=True) if d >= c[0]]
    return kept


def search_layer(
    store: VectorStore,
    links: dict[int, list[int]],
    query: Floats,
    entries: list[int],
    ef: int,
    allowed: NDArray[np.bool_] | None = None,
) -> list[Candidate]:
    """Best-first search in one layer (algorithm 2): up to `ef` nearest nodes found, sorted by (distance, id).

    At most `ef` entries are given. Repeatedly expand the closest unexpanded node. Stop when none is left, or when
    `ef` results are held and that node is strictly farther than the worst of them. A neighbour seen for the first
    time (its distance is computed once, then never again) is queued, and becomes a result, only while fewer than
    `ef` results are held or it is strictly closer than the worst result (distances only, ids do not matter). With
    `allowed`, nodes where it is False are walked through but never become results.
    """
    visited = set(entries)
    frontier: list[Candidate] = []
    results: list[Candidate] = []  # max-heap: (-distance, -id)

    def visit(nodes: list[int]) -> None:
        for distance, node in zip(store.distances(query, nodes), nodes, strict=True):
            if len(results) == ef and distance >= -results[0][0]:
                continue
            heapq.heappush(frontier, (distance, node))
            if allowed is None or allowed[node]:
                heapq.heappush(results, (-distance, -node))
                if len(results) > ef:
                    heapq.heappop(results)

    visit(entries)
    while frontier:
        distance, node = heapq.heappop(frontier)
        if len(results) == ef and distance > -results[0][0]:
            break
        fresh = [other for other in links[node] if other not in visited]
        visited.update(fresh)
        visit(fresh)
    return sorted((-d, -node) for d, node in results)


class HNSWIndex:
    """Hierarchical navigable small world graph (Malkov and Yashunin, 2018)."""

    def __init__(
        self, dim: int, m: int, ef_construction: int, rng: np.random.Generator, select: Selector = select_diverse
    ) -> None:
        """`m` links per new node; at most 2m per node on layer 0 and m above. ValueError unless m >= 2 and
        ef_construction >= m."""
        if m < 2 or ef_construction < m:
            raise ValueError("need m >= 2 and ef_construction >= m")
        self.store = VectorStore(dim)
        self.m = m
        self.ef_construction = ef_construction
        self.level_scale = 1.0 / math.log(m)
        self.layers: list[dict[int, list[int]]] = []  # layers[l][node] = neighbour ids of node on layer l
        self.entry: int | None = None
        self._rng = rng
        self._select = select

    def __len__(self) -> int:
        return len(self.store)

    def max_degree(self, layer: int) -> int:
        """2m on layer 0, m above."""
        return 2 * self.m if layer == 0 else self.m

    def add(self, vector: Floats) -> int:
        """Insert one vector (algorithm 1) and return its id.

        ValueError when the vector has the wrong shape or is not finite; the index and its generator are then unchanged.
        """
        _check_vector(vector, self.store.dim)
        level = sample_level(self._rng, self.level_scale)
        node = self.store.append(vector)
        top = len(self.layers) - 1
        if self.entry is not None:
            entries = self._descend(vector, stop_above=level)
            for layer in range(min(top, level), -1, -1):
                found = search_layer(self.store, self.layers[layer], vector, entries, self.ef_construction)
                self._connect(layer, node, self._select(self.store, found, self.m))
                entries = [other for _, other in found]
        for layer in range(top + 1, level + 1):
            self.layers.append({node: []})
        if level > top:
            self.entry = node
        return node

    def search(self, query: Floats, k: int, ef: int, allowed: NDArray[np.bool_] | None = None) -> Neighbors:
        """Up to k nearest neighbours (algorithm 5), using max(ef, k) candidates on layer 0.

        `allowed` (one bool per stored vector) filters layer 0 only. An empty index gives an empty result.
        ValueError when k < 1, ef < 1, the query is invalid or `allowed` has the wrong length.
        """
        _check_vector(query, self.store.dim)
        if k < 1 or ef < 1:
            raise ValueError("k and ef must be positive")
        if allowed is not None and allowed.shape != (len(self),):
            raise ValueError("allowed must have one entry per stored vector")
        if self.entry is None:
            return Neighbors(np.empty(0, dtype=np.int64), np.empty(0))
        entries = self._descend(query, stop_above=0)
        best = search_layer(self.store, self.layers[0], query, entries, max(ef, k), allowed)[:k]
        return Neighbors(np.array([n for _, n in best], dtype=np.int64), np.array([d for d, _ in best], dtype=float))

    def _descend(self, query: Floats, stop_above: int) -> list[int]:
        """Greedy search (ef = 1) from the top layer down to layer stop_above + 1; the entry for the layer below."""
        assert self.entry is not None
        entries = [self.entry]
        for layer in range(len(self.layers) - 1, stop_above, -1):
            entries = [node for _, node in search_layer(self.store, self.layers[layer], query, entries, ef=1)]
        return entries

    def _connect(self, layer: int, node: int, neighbors: list[int]) -> None:
        """Link node to its neighbours both ways; a neighbour over its degree limit re-selects its links."""
        links = self.layers[layer]
        links[node] = list(neighbors)
        limit = self.max_degree(layer)
        for other in neighbors:
            links[other].append(node)
            if len(links[other]) > limit:
                distances = self.store.distances(self.store.vector(other), links[other])
                links[other] = self._select(self.store, list(zip(distances, links[other], strict=True)), limit)


def bytes_per_vector(dim: int, m: int) -> float:
    """Expected bytes per vector in hnswlib's layout.

    Layer 0: FP32 vector, 2m ids and the list length, an 8-byte label. Each higher layer: m ids and the length; a node
    is on 1 / (m - 1) higher layers on average, because it reaches layer l with probability m^-l.
    ValueError unless dim >= 1 and m >= 2.
    """
    if dim < 1 or m < 2:
        raise ValueError("need dim >= 1 and m >= 2")
    base = dim * FLOAT_BYTES + (2 * m + 1) * ID_BYTES + LABEL_BYTES
    return base + (m + 1) * ID_BYTES / (m - 1)


if __name__ == "__main__":
    generator = np.random.default_rng(0)
    data = generator.standard_normal((1_000, 16))
    index = HNSWIndex(dim=16, m=8, ef_construction=64, rng=generator)
    for row in data:
        index.add(row)
    queries = generator.standard_normal((50, 16))
    nearest = np.array([exact_search(data, q, 10).ids for q in queries])
    print("nodes per layer:", [len(layer) for layer in index.layers])
    for ef_search in (10, 40, 160):
        index.store.n_distances = 0
        ids = np.array([index.search(q, 10, ef_search).ids for q in queries])
        work = index.store.n_distances / len(queries)
        print(f"ef = {ef_search:3d}: recall@10 {recall_at_k(ids, nearest):.3f}, {work:.0f} distances of {len(data)}")
