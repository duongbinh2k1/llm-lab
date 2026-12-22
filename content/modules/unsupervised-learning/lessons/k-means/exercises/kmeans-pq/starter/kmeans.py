"""k-means++ seeding, Lloyd iterations with a fixed empty-cluster rule, and product quantization with ADC."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_PQ_CENTROIDS = 256  # one uint8 code per sub-vector


@dataclass(frozen=True)
class KMeansResult:
    centers: np.ndarray  # shape (k, d)
    labels: np.ndarray  # shape (n,), int64
    inertia: float  # sum of squared distances of the points to their assigned centers
    n_iter: int  # assignment steps run, including the final one that changed nothing
    history: np.ndarray  # inertia after each assignment step, shape (n_iter,)


def as_points(X: object) -> np.ndarray:
    """A float64 copy of a finite (n, d) array with n >= 1 and d >= 1; ValueError otherwise."""
    X = np.array(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError(f"need a 2-D array of shape (n, d) with n, d >= 1, got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError("points must be finite")
    return X


def squared_distances(X: object, centers: object) -> np.ndarray:
    """(n, k) matrix of ||x_i - c_j||², computed as ||x||² - 2 x·c + ||c||² and clipped below at 0.

    ValueError when X or centers is not a finite 2-D array, or their widths differ.
    """
    raise NotImplementedError


def kmeans_plusplus(X: object, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices (k,) of the k-means++ seeds, drawn from rng in exactly this order.

    First index: int(rng.integers(n)). Keep d2[i] = squared distance from point i to its nearest chosen seed, where
    the distance to seed s is np.sum((X - X[s]) ** 2, axis=1). Each next index: cum = np.cumsum(d2), u = rng.random(),
    index = np.searchsorted(cum, u * cum[-1], side="right"); then d2 = np.minimum(d2, distances to the new seed).
    ValueError when k < 1 or k > n, or when cum[-1] == 0 before k seeds are chosen (fewer than k distinct points).
    """
    raise NotImplementedError


def update_centers(X: object, labels: object, point_cost: object, k: int) -> np.ndarray:
    """New (k, d) centers: the mean of each cluster's points.

    Empty clusters, in increasing cluster index, take the points with the largest point_cost in decreasing order of
    cost (ties: lower point index first), each point at most once. ValueError when labels is not an integer array of
    shape (n,) with values in [0, k) or point_cost does not have shape (n,).
    """
    raise NotImplementedError


def lloyd(X: object, init_centers: object, max_iter: int = 300) -> KMeansResult:
    """Lloyd's algorithm from init_centers.

    Each step: labels = argmin over squared_distances (lowest center index on ties), record the inertia of that
    assignment; stop if labels equal the previous step's labels, else centers = update_centers(X, labels, cost, k)
    with cost = each point's squared distance to its assigned center. The returned centers are the ones the final
    labels were assigned to. RuntimeError when max_iter steps pass without two equal consecutive labelings;
    ValueError when max_iter < 1, the widths differ, or k > n.
    """
    raise NotImplementedError


def inertia(X: object, centers: object) -> float:
    """Sum over points of the squared distance to the nearest center."""
    raise NotImplementedError


def kmeans(X: object, k: int, n_init: int = 1, seed: int | list[int] = 0, max_iter: int = 300) -> KMeansResult:
    """Best of n_init runs of lloyd(X, X[kmeans_plusplus(X, k, rng)]) sharing one rng = np.random.default_rng(seed).

    The run with the strictly lowest inertia wins (the earliest run on ties). ValueError when n_init < 1.
    """
    raise NotImplementedError


def as_codebooks(codebooks: object) -> np.ndarray:
    """A float64 copy of finite codebooks of shape (m, ks, ds) with 1 <= ks <= 256; ValueError otherwise."""
    books = np.array(codebooks, dtype=np.float64)
    if books.ndim != 3 or min(books.shape) < 1 or books.shape[1] > MAX_PQ_CENTROIDS or not np.isfinite(books).all():
        raise ValueError(f"codebooks must be finite with shape (m, ks, ds), 1 <= ks <= 256, got {books.shape}")
    return books


def as_codes(codes: object, m: int, ks: int) -> np.ndarray:
    """A copy of an integer code array of shape (n, m) with values in [0, ks); ValueError otherwise."""
    codes = np.array(codes)
    if codes.ndim != 2 or codes.shape[1] != m or not np.issubdtype(codes.dtype, np.integer):
        raise ValueError(f"codes must be an integer array of shape (n, {m})")
    if codes.size and (codes.min() < 0 or codes.max() >= ks):
        raise ValueError(f"codes must lie in [0, {ks})")
    return codes


def pq_train(X: object, m: int, ks: int, seed: int = 0) -> np.ndarray:
    """Codebooks (m, ks, ds) with ds = d // m: codebook j = kmeans(X[:, j*ds:(j+1)*ds], ks, seed=[seed, j]).centers.

    The seed [seed, j] gives each subspace its own random stream: with seed + j, subspace 1 of seed 0 and subspace 0 of
    seed 1 would draw the same numbers.

    ValueError when m < 1, d is not divisible by m, or ks is not in [1, min(256, n)].
    """
    raise NotImplementedError


def pq_encode(X: object, codebooks: object) -> np.ndarray:
    """Codes (n, m) as uint8: code[i, j] = index of the codeword of codebook j nearest to sub-vector j of row i.

    Ties go to the lower codeword index. ValueError when X has a width other than m * ds.
    """
    raise NotImplementedError


def pq_decode(codes: object, codebooks: object) -> np.ndarray:
    """Reconstruction (n, m * ds): row i is the concatenation of codebooks[j, codes[i, j]] for j = 0..m-1.

    ValueError when codes is not an integer array of shape (n, m) with values in [0, ks).
    """
    raise NotImplementedError


def adc_distances(queries: object, codes: object, codebooks: object) -> np.ndarray:
    """Asymmetric distance computation: (q, n) approximate squared distances from raw queries to encoded vectors.

    For each sub-space j build the table T_j = squared_distances(queries[:, j*ds:(j+1)*ds], codebooks[j]) of shape
    (q, ks), then sum the looked-up entries T_j[:, codes[:, j]] over j. Equals ||query - pq_decode(codes)||² without
    decoding anything. ValueError for mismatched widths or invalid codes.
    """
    raise NotImplementedError
