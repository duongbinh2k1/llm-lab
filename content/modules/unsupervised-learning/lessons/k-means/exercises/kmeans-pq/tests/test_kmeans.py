import ast
from pathlib import Path

import kmeans as kmeans_module
import numpy as np
import pytest
from kmeans import (
    KMeansResult,
    adc_distances,
    inertia,
    kmeans,
    kmeans_plusplus,
    lloyd,
    pq_decode,
    pq_encode,
    pq_train,
    squared_distances,
    update_centers,
)


def blobs(seed=0, n_per=60, k=4, d=2, spread=0.4, scale=6.0):
    rng = np.random.default_rng(seed)
    means = rng.normal(0, scale, (k, d))
    X = np.concatenate([m + rng.normal(0, spread, (n_per, d)) for m in means])
    return X, np.repeat(np.arange(k), n_per)


def brute_d2(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def reference_seeds(X, k, seed):
    """k-means++ exactly as specified, written independently with Python loops."""
    rng = np.random.default_rng(seed)
    n = len(X)
    seeds = [int(rng.integers(n))]
    d2 = np.array([np.sum((X[i] - X[seeds[0]]) ** 2) for i in range(n)])
    while len(seeds) < k:
        cum = np.cumsum(d2)
        target = rng.random() * cum[-1]
        index = next(i for i in range(n) if cum[i] > target)
        seeds.append(index)
        d2 = np.minimum(d2, [np.sum((X[i] - X[index]) ** 2) for i in range(n)])
    return seeds


def embeddings(seed=0, n=600, d=16):
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(d, d)) * (0.8 ** np.arange(d))
    centers = rng.normal(0, 3, (12, d))
    return centers[rng.integers(12, size=n)] @ basis + rng.normal(size=(n, d))


class TestSquaredDistances:
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        X, C = rng.normal(size=(50, 7)), rng.normal(size=(9, 7))
        np.testing.assert_allclose(squared_distances(X, C), brute_d2(X, C), rtol=1e-10, atol=1e-10)

    def test_is_never_negative_for_coincident_points(self):
        X = 1e4 + np.random.default_rng(0).normal(size=(20, 8))  # the expansion cancels badly here
        d2 = squared_distances(X, X)
        assert d2.shape == (20, 20) and (d2 >= 0).all()

    @pytest.mark.parametrize(
        "X, C", [(np.ones((3, 2)), np.ones((2, 3))), (np.ones(3), np.ones((2, 3))), ([[np.nan, 1.0]], [[0.0, 0.0]])]
    )
    def test_rejects_bad_shapes_and_values(self, X, C):
        with pytest.raises(ValueError):
            squared_distances(X, C)


class TestKMeansPlusPlus:
    @pytest.mark.parametrize("seed, k", [(1, 4), (3, 12)])
    def test_follows_the_rng_contract_exactly(self, seed, k):
        X, _ = blobs(seed, k=4)
        got = kmeans_plusplus(X, k, np.random.default_rng(seed))
        assert got.shape == (k,) and np.issubdtype(got.dtype, np.integer)
        assert got.tolist() == reference_seeds(X, k, seed)

    def test_never_picks_a_point_twice_or_a_duplicate_of_a_seed(self):
        X = np.repeat(np.arange(6, dtype=float)[:, None], 5, axis=0)
        seeds = kmeans_plusplus(X, 6, np.random.default_rng(5))
        assert sorted(X[seeds, 0].tolist()) == [0, 1, 2, 3, 4, 5]

    def test_seeds_land_in_separate_well_separated_blobs(self):
        X, truth = blobs(6, k=5, spread=0.05, scale=20)
        for seed in range(10):
            seeds = kmeans_plusplus(X, 5, np.random.default_rng(seed))
            assert len(set(truth[seeds].tolist())) == 5

    def test_rejects_too_few_distinct_points(self):
        X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        with pytest.raises(ValueError):
            kmeans_plusplus(X, 3, np.random.default_rng(0))

    @pytest.mark.parametrize("k", [0, 11])
    def test_rejects_k_out_of_range(self, k):
        with pytest.raises(ValueError):
            kmeans_plusplus(np.arange(20.0).reshape(10, 2), k, np.random.default_rng(0))


class TestUpdateCenters:
    def test_means_of_each_cluster(self):
        X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0], [12.0, 14.0]])
        centers = update_centers(X, [0, 0, 1, 1], np.zeros(4), 2)
        np.testing.assert_allclose(centers, [[1.0, 0.0], [11.0, 12.0]])

    def test_empty_clusters_take_the_costliest_points_in_order(self):
        X = np.arange(12.0).reshape(6, 2)
        labels = np.array([1, 1, 1, 3, 3, 3])
        cost = np.array([5.0, 9.0, 1.0, 9.0, 0.0, 7.0])
        centers = update_centers(X, labels, cost, 5)
        np.testing.assert_allclose(centers[0], X[1])  # cost 9, lower index wins the tie
        np.testing.assert_allclose(centers[2], X[3])
        np.testing.assert_allclose(centers[4], X[5])
        np.testing.assert_allclose(centers[1], X[:3].mean(axis=0))
        np.testing.assert_allclose(centers[3], X[3:].mean(axis=0))

    @pytest.mark.parametrize("labels", [[0, 1, 2], [0.0, 1.0, 1.0], [-1, 0, 1]])
    def test_rejects_bad_labels(self, labels):
        with pytest.raises(ValueError):
            update_centers(np.ones((3, 2)), labels, np.zeros(3), 2)


class TestLloyd:
    def test_hand_example_in_one_dimension(self):
        X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
        result = lloyd(X, [[1.0], [2.0]])
        assert isinstance(result, KMeansResult)
        np.testing.assert_allclose(result.centers, [[2.0], [11.0]])
        assert result.labels.tolist() == [0, 0, 0, 1, 1, 1]
        assert result.inertia == pytest.approx(4.0)
        np.testing.assert_allclose(result.history, [246.0, 41.68, 4.0])
        assert result.n_iter == 3

    def test_objective_never_increases(self):
        X = embeddings(1)
        result = lloyd(X, X[:10])
        assert result.n_iter == len(result.history) >= 3
        assert np.all(np.diff(result.history) <= 1e-9 * result.history[0])

    def test_result_is_a_fixed_point(self):
        X = embeddings(2)
        result = lloyd(X, X[kmeans_plusplus(X, 8, np.random.default_rng(2))])
        d2 = brute_d2(X, result.centers)
        assert np.array_equal(result.labels, d2.argmin(axis=1)), "every point is assigned to its nearest center"
        for j in range(8):
            np.testing.assert_allclose(result.centers[j], X[result.labels == j].mean(axis=0), atol=1e-10)
        assert result.inertia == pytest.approx(d2.min(axis=1).sum(), rel=1e-10)
        assert result.inertia == pytest.approx(result.history[-1])

    def test_ties_go_to_the_lower_center_index(self):
        X = np.array([[0.0], [2.0], [4.0]])
        result = lloyd(X, [[1.0], [3.0]], max_iter=5)
        assert result.labels[1] == 0

    def test_relocates_an_empty_cluster_and_recovers_the_blobs(self):
        X, truth = blobs(3, k=3, spread=0.2, scale=10)
        init = np.array([X[0], X[1], [1e3, 1e3]])
        result = lloyd(X, init)
        assert result.history[1] < result.history[0]
        assert len(set(zip(result.labels.tolist(), truth.tolist(), strict=True))) == 3

    def test_raises_when_it_runs_out_of_steps(self):
        X = embeddings(4)
        with pytest.raises(RuntimeError) as info:
            lloyd(X, X[:10], max_iter=2)
        assert not isinstance(info.value, NotImplementedError)

    @pytest.mark.parametrize("init", [np.ones((3, 5)), np.ones((61, 2))])
    def test_rejects_bad_centers(self, init):
        X, _ = blobs(0, n_per=15)
        with pytest.raises(ValueError):
            lloyd(X, init)

    def test_does_not_modify_its_inputs(self):
        X, _ = blobs(5)
        init = X[:4].copy()
        copies = X.copy(), init.copy()
        lloyd(X, init)
        np.testing.assert_array_equal(X, copies[0])
        np.testing.assert_array_equal(init, copies[1])


class TestKMeans:
    def test_one_run_equals_lloyd_from_plusplus_seeds(self):
        X = embeddings(6)
        seeds = kmeans_plusplus(X, 6, np.random.default_rng(11))
        want = lloyd(X, X[seeds])
        got = kmeans(X, 6, n_init=1, seed=11)
        np.testing.assert_array_equal(got.labels, want.labels)
        np.testing.assert_allclose(got.centers, want.centers)

    def test_keeps_the_best_of_several_runs_from_one_shared_rng(self):
        X = embeddings(6)
        rng = np.random.default_rng(2)
        runs = [lloyd(X, X[kmeans_plusplus(X, 10, rng)]).inertia for _ in range(5)]
        assert min(runs) < min(runs[0], runs[-1]), "neither the first nor the last run is the best"
        best = kmeans(X, 10, n_init=5, seed=2)
        assert best.inertia == pytest.approx(min(runs))

    def test_inertia_matches_the_result(self):
        X = embeddings(8)
        result = kmeans(X, 5, seed=1)
        assert inertia(X, result.centers) == pytest.approx(result.inertia, rel=1e-10)
        assert inertia(X, result.centers) < inertia(X, X[:5])

    def test_rejects_bad_n_init(self):
        with pytest.raises(ValueError):
            kmeans(embeddings(0), 3, n_init=0)


class TestProductQuantization:
    def test_codebooks_are_kmeans_on_each_subspace(self):
        X = embeddings(9, d=12)
        books = pq_train(X, m=3, ks=16, seed=4)
        assert books.shape == (3, 16, 4)
        for j in range(3):
            want = kmeans(X[:, 4 * j : 4 * j + 4], 16, seed=[4, j]).centers
            np.testing.assert_allclose(books[j], want)

    def test_codes_are_uint8_and_pick_the_nearest_codeword(self):
        X = embeddings(10, d=16)
        books = pq_train(X, m=4, ks=32)
        codes = pq_encode(X, books)
        assert codes.dtype == np.uint8 and codes.shape == (len(X), 4)
        for j in range(4):
            sub = X[:, 4 * j : 4 * j + 4]
            np.testing.assert_array_equal(codes[:, j], brute_d2(sub, books[j]).argmin(axis=1))

    def test_one_vector_shrinks_to_m_bytes(self):
        X = embeddings(11, d=16).astype(np.float32)
        codes = pq_encode(X, pq_train(X, m=8, ks=256))
        assert codes.nbytes == 8 * len(X)
        assert X.nbytes // codes.nbytes == 8

    def test_decode_concatenates_codewords_and_reencodes_to_the_same_codes(self):
        X = embeddings(12, d=8)
        books = pq_train(X, m=2, ks=8)
        codes = pq_encode(X, books)
        recon = pq_decode(codes, books)
        np.testing.assert_allclose(recon[5], np.concatenate([books[0, codes[5, 0]], books[1, codes[5, 1]]]))
        np.testing.assert_array_equal(pq_encode(recon, books), codes)

    def test_more_subspaces_reconstruct_better(self):
        X = embeddings(13, d=16)
        errors = []
        for m in (4, 8, 16):
            books = pq_train(X, m=m, ks=16)
            errors.append(np.sum((X - pq_decode(pq_encode(X, books), books)) ** 2))
        assert errors[0] > errors[1] > errors[2]

    def test_adc_equals_the_distance_to_the_decoded_vectors(self):
        X = embeddings(14, d=16)
        books = pq_train(X[:400], m=4, ks=32)
        codes = pq_encode(X[400:], books)
        queries = embeddings(15, n=7, d=16)
        np.testing.assert_allclose(
            adc_distances(queries, codes, books), brute_d2(queries, pq_decode(codes, books)), rtol=1e-9, atol=1e-9
        )

    def test_adc_ranking_recalls_most_true_neighbours(self):
        X = embeddings(16, n=1000, d=16)
        books = pq_train(X, m=8, ks=64)
        codes = pq_encode(X, books)
        queries = embeddings(17, n=20, d=16)
        true = np.argsort(brute_d2(queries, X), axis=1)[:, :10]
        approx = np.argsort(adc_distances(queries, codes, books), axis=1)[:, :10]
        recall = np.mean([len(set(t) & set(a)) / 10 for t, a in zip(true, approx, strict=True)])
        assert recall >= 0.6

    @pytest.mark.parametrize("m, ks", [(3, 16), (0, 16), (4, 0), (4, 257)])
    def test_train_rejects_bad_parameters(self, m, ks):
        with pytest.raises(ValueError):
            pq_train(embeddings(0, d=16), m=m, ks=ks)

    @pytest.mark.parametrize("codes", [np.full((2, 4), 16), np.zeros((2, 3), dtype=int), np.zeros((2, 4)) + 0.5])
    def test_decode_and_adc_reject_bad_codes(self, codes):
        books = np.zeros((4, 16, 2))
        with pytest.raises(ValueError):
            pq_decode(codes, books)
        with pytest.raises(ValueError):
            adc_distances(np.zeros((1, 8)), codes, books)

    def test_encode_rejects_a_width_mismatch(self):
        with pytest.raises(ValueError):
            pq_encode(np.zeros((3, 10)), np.zeros((4, 16, 2)))


def test_lloyd_may_use_exactly_max_iter_steps():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    assert lloyd(X, [[1.0], [2.0]], max_iter=3).n_iter == 3
    with pytest.raises(RuntimeError) as info:
        lloyd(X, [[1.0], [2.0]], max_iter=2)
    assert not isinstance(info.value, NotImplementedError)


def test_lloyd_rejects_max_iter_below_one():
    with pytest.raises(ValueError):
        lloyd(np.arange(6.0).reshape(3, 2), np.arange(4.0).reshape(2, 2), max_iter=0)


def test_update_centers_rejects_a_cost_of_the_wrong_shape():
    with pytest.raises(ValueError):
        update_centers(np.ones((3, 2)), [0, 1, 1], np.zeros(2), 2)


def test_kmeans_keeps_the_earliest_of_tied_runs(monkeypatch):
    inertias = [5.0, 3.0, 3.0, 4.0]
    runs = []

    def fake_lloyd(X, init_centers, max_iter=300):
        value = inertias[len(runs)]
        runs.append(KMeansResult(np.asarray(init_centers), np.zeros(len(X), dtype=np.int64), value, len(runs) + 1, []))
        return runs[-1]

    monkeypatch.setattr(kmeans_module, "lloyd", fake_lloyd)
    best = kmeans(embeddings(0, n=40, d=2), 3, n_init=4)
    assert len(runs) == 4
    assert best is runs[1], "the second run is the earliest one with the lowest inertia"


def test_adc_rejects_queries_of_the_wrong_width():
    with pytest.raises(ValueError):
        adc_distances(np.zeros((1, 10)), np.zeros((2, 4), dtype=int), np.zeros((4, 16, 2)))


def test_adc_never_decodes(monkeypatch):
    X = embeddings(14, n=200, d=8)
    books = pq_train(X, m=2, ks=8)
    codes = pq_encode(X, books)
    queries = embeddings(15, n=3, d=8)
    want = brute_d2(queries, pq_decode(codes, books))

    def no_decode(*args, **kwargs):
        raise AssertionError("adc_distances must look distances up in per-subspace tables, not decode")

    monkeypatch.setattr(kmeans_module, "pq_decode", no_decode)
    np.testing.assert_allclose(adc_distances(queries, codes, books), want, rtol=1e-9, atol=1e-9)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "kmeans.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "numpy", "typing"}, f"do not import {sorted(modules)}"
