"""Random projections, random-hyperplane LSH and an HNSW index, with every distance computation counted.

Vectors are rows. Distances are squared Euclidean; for unit vectors they rank like cosine similarity.
"""

from __future__ import annotations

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
    raise NotImplementedError


# ------------------------------------------------------------------------------------------------ random projection
def jl_dimension(n_points: int, epsilon: float, delta: float) -> int:
    """Smallest integer k with n(n-1) * exp(-(k/2) * (eps^2/2 - eps^3/3)) <= delta.

    With that k, all n(n-1)/2 pairwise squared distances are kept within 1 +- eps with probability >= 1 - delta.
    ValueError unless n_points >= 2, 0 < epsilon < 1 and 0 < delta < 1.
    """
    raise NotImplementedError


def random_projection(x: Floats, k: int, rng: np.random.Generator) -> Floats:
    """x @ R / sqrt(k) with R = rng.standard_normal((d, k)): squared lengths are kept in expectation.

    ValueError unless x is a non-empty 2-D array and k >= 1.
    """
    raise NotImplementedError


# ------------------------------------------------------------------------------------------------ hyperplane LSH
def hyperplane_signatures(x: Floats, planes: Floats) -> Bytes:
    """One bit per plane: 1 where x_i . plane_j >= 0, packed with np.packbits (rows of ceil(b / 8) bytes).

    ValueError unless x and planes are non-empty 2-D arrays with the same number of columns.
    """
    raise NotImplementedError


def hamming_distances(signature: Bytes, signatures: Bytes) -> Ints:
    """Number of differing bits between one packed signature (1-D) and each row of `signatures` (2-D).

    ValueError unless a row of `signatures` has as many bytes as `signature`.
    """
    raise NotImplementedError


def estimate_cosine(hamming: Ints, n_bits: int) -> Floats:
    """cos(pi * h / n_bits): the cosine whose expected Hamming distance is h. ValueError unless n_bits >= 1
    and 0 <= h <= n_bits."""
    raise NotImplementedError


def lsh_search(
    vectors: Floats, signatures: Bytes, planes: Floats, query: Floats, k: int, n_candidates: int
) -> Neighbors:
    """Scan signatures, keep the `n_candidates` smallest Hamming distances (ties: smaller id), re-rank them exactly.

    ValueError unless 1 <= k <= n_candidates <= len(vectors).
    """
    raise NotImplementedError


# ------------------------------------------------------------------------------------------------ HNSW
def sample_level(rng: np.random.Generator, level_scale: float) -> int:
    """floor(-ln(1 - u) * level_scale) with u = rng.random(), one draw. (1 - u is in (0, 1], so the log is finite.)"""
    raise NotImplementedError


def select_diverse(store: VectorStore, candidates: list[Candidate], m: int) -> list[int]:
    """The selection heuristic (algorithm 4, no extension, no pruned connections kept).

    Go through the candidates in increasing (distance, id) order. Keep one unless an already kept neighbour is
    strictly closer to it than the base point is. Stop at m kept. Fewer than m may be returned.
    """
    raise NotImplementedError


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
    raise NotImplementedError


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
        raise NotImplementedError

    def search(self, query: Floats, k: int, ef: int, allowed: NDArray[np.bool_] | None = None) -> Neighbors:
        """Up to k nearest neighbours (algorithm 5), using max(ef, k) candidates on layer 0.

        `allowed` (one bool per stored vector) filters layer 0 only. An empty index gives an empty result.
        ValueError when k < 1, ef < 1, the query is invalid or `allowed` has the wrong length.
        """
        raise NotImplementedError

    def _descend(self, query: Floats, stop_above: int) -> list[int]:
        """Greedy search (ef = 1) from the top layer down to layer stop_above + 1; the entry for the layer below."""
        raise NotImplementedError

    def _connect(self, layer: int, node: int, neighbors: list[int]) -> None:
        """Link node to its neighbours both ways; a neighbour over its degree limit re-selects its links."""
        raise NotImplementedError


def bytes_per_vector(dim: int, m: int) -> float:
    """Expected bytes per vector in hnswlib's layout.

    Layer 0: FP32 vector, 2m ids and the list length, an 8-byte label. Each higher layer: m ids and the length; a node
    is on 1 / (m - 1) higher layers on average, because it reaches layer l with probability m^-l.
    ValueError unless dim >= 1 and m >= 2.
    """
    raise NotImplementedError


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
