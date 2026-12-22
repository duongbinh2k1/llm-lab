import ast
from pathlib import Path

import numpy as np
import pytest
from pca import (
    PCAModel,
    flip_signs,
    n_components_for_ratio,
    pca_fit,
    pca_inverse_transform,
    pca_transform,
    randomized_svd,
)


def correlated(seed=0, n=200, d=6, decay=0.6):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    scales = 3.0 * decay ** np.arange(d)
    return (rng.normal(size=(n, d)) * scales) @ basis.T + rng.normal(0, 5, d)


def spectrum_matrix(seed, m, n, singular_values):
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(m, len(singular_values))))
    v, _ = np.linalg.qr(rng.normal(size=(n, len(singular_values))))
    return (u * singular_values) @ v.T


HAND = np.array([[8.0, 6.0], [-8.0, -6.0], [-3.0, 4.0], [3.0, -4.0]]) + np.array([10.0, -2.0])


class TestFlipSigns:
    def test_largest_entry_of_each_row_becomes_positive(self):
        U = np.arange(6.0).reshape(3, 2)
        Vt = np.array([[0.6, -0.8, 0.0], [-0.5, 0.5, 0.1]])
        u2, vt2 = flip_signs(U, Vt)
        np.testing.assert_allclose(vt2, [[-0.6, 0.8, 0.0], [0.5, -0.5, -0.1]])
        np.testing.assert_allclose(u2, U * [-1.0, -1.0])

    def test_keeps_the_product_and_inputs(self):
        A = correlated(1)[:20]
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        copies = u.copy(), vt.copy()
        u2, vt2 = flip_signs(u, vt)
        np.testing.assert_allclose((u2 * s) @ vt2, A, atol=1e-10)
        np.testing.assert_array_equal(u, copies[0])
        np.testing.assert_array_equal(vt, copies[1])


class TestFit:
    def test_hand_example(self):
        model = pca_fit(HAND)
        assert isinstance(model, PCAModel)
        np.testing.assert_allclose(model.mean, [10.0, -2.0])
        np.testing.assert_allclose(model.singular_values, np.sqrt([200.0, 50.0]))
        np.testing.assert_allclose(model.explained_variance, [200.0 / 3.0, 50.0 / 3.0])
        np.testing.assert_allclose(model.explained_variance_ratio, [0.8, 0.2])
        np.testing.assert_allclose(model.components, [[0.8, 0.6], [-0.6, 0.8]])
        assert model.n_samples == 4

    def test_matches_the_eigendecomposition_of_the_covariance(self):
        X = correlated(2)
        model = pca_fit(X)
        values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
        np.testing.assert_allclose(model.explained_variance, values[::-1], rtol=1e-9)
        overlaps = np.abs(np.sum(model.components * vectors[:, ::-1].T, axis=1))
        np.testing.assert_allclose(overlaps, 1.0, atol=1e-8)

    def test_components_are_orthonormal_and_signs_follow_the_convention(self):
        model = pca_fit(correlated(3, d=8))
        np.testing.assert_allclose(model.components @ model.components.T, np.eye(8), atol=1e-12)
        pivots = model.components[np.arange(8), np.argmax(np.abs(model.components), axis=1)]
        assert (pivots > 0).all()

    def test_truncation_keeps_the_leading_components_and_full_ratios(self):
        X = correlated(4)
        full, three = pca_fit(X), pca_fit(X, 3)
        np.testing.assert_allclose(three.components, full.components[:3])
        np.testing.assert_allclose(three.explained_variance_ratio, full.explained_variance_ratio[:3])
        assert full.explained_variance_ratio.sum() == pytest.approx(1.0)
        assert three.explained_variance_ratio.sum() < 1.0

    def test_wide_data_has_at_most_n_components(self):
        X = np.random.default_rng(5).normal(size=(5, 30))
        model = pca_fit(X)
        assert model.components.shape == (5, 30)
        assert model.singular_values[-1] < 1e-10

    def test_is_unchanged_by_shifting_the_data(self):
        X = correlated(6)
        a, b = pca_fit(X, 3), pca_fit(X + 1e3, 3)
        np.testing.assert_allclose(a.components, b.components, atol=1e-8)
        np.testing.assert_allclose(a.explained_variance, b.explained_variance, rtol=1e-8)

    @pytest.mark.parametrize("k", [0, 7, -1])
    def test_rejects_bad_n_components(self, k):
        with pytest.raises(ValueError):
            pca_fit(correlated(0), k)

    @pytest.mark.parametrize("X", [np.ones((5, 3)), np.ones((1, 3)), np.ones(4), [[0.0, np.inf], [1.0, 2.0]]])
    def test_rejects_degenerate_data(self, X):
        with pytest.raises(ValueError):
            pca_fit(X)

    def test_does_not_modify_its_input(self):
        X = correlated(7)
        copy = X.copy()
        pca_fit(X, 2)
        np.testing.assert_array_equal(X, copy)


class TestTransform:
    def test_hand_scores(self):
        model = pca_fit(HAND)
        scores = pca_transform(model, HAND)
        np.testing.assert_allclose(scores, [[10.0, 0.0], [-10.0, 0.0], [0.0, 5.0], [0.0, -5.0]], atol=1e-12)

    def test_scores_are_uncorrelated_with_the_explained_variances(self):
        X = correlated(8)
        model = pca_fit(X)
        cov = np.cov(pca_transform(model, X), rowvar=False)
        np.testing.assert_allclose(cov, np.diag(model.explained_variance), atol=1e-9)

    def test_whitened_scores_have_identity_covariance(self):
        X = correlated(9)
        model = pca_fit(X, 4)
        cov = np.cov(pca_transform(model, X, whiten=True), rowvar=False)
        np.testing.assert_allclose(cov, np.eye(4), atol=1e-9)

    def test_full_rank_round_trip_is_exact(self):
        X = correlated(10)
        model = pca_fit(X)
        for whiten in (False, True):
            back = pca_inverse_transform(model, pca_transform(model, X, whiten), whiten)
            np.testing.assert_allclose(back, X, atol=1e-9)

    def test_reconstruction_error_is_the_discarded_energy(self):
        X = correlated(11)
        full = pca_fit(X)
        for k in (1, 3, 5):
            model = pca_fit(X, k)
            error = np.sum((X - pca_inverse_transform(model, pca_transform(model, X))) ** 2)
            assert error == pytest.approx(np.sum(full.singular_values[k:] ** 2), rel=1e-8)

    def test_beats_any_other_projection_of_the_same_size(self):
        X = correlated(12, d=8)
        model = pca_fit(X, 3)
        best = np.sum((X - pca_inverse_transform(model, pca_transform(model, X))) ** 2)
        rng = np.random.default_rng(12)
        xc = X - X.mean(axis=0)
        for _ in range(20):
            q, _ = np.linalg.qr(rng.normal(size=(8, 3)))
            assert np.sum((xc - xc @ q @ q.T) ** 2) >= best

    def test_new_data_uses_the_training_mean(self):
        X = correlated(13)
        model = pca_fit(X[:150], 2)
        new = X[150:]
        want = (new - X[:150].mean(axis=0)) @ model.components.T
        np.testing.assert_allclose(pca_transform(model, new), want)

    def test_rejects_wrong_widths(self):
        model = pca_fit(correlated(14), 2)
        with pytest.raises(ValueError):
            pca_transform(model, np.ones((3, 5)))
        with pytest.raises(ValueError):
            pca_inverse_transform(model, np.ones((3, 3)))

    def test_refuses_to_whiten_a_zero_variance_component(self):
        X = np.random.default_rng(15).normal(size=(10, 2)) @ np.ones((2, 3))
        model = pca_fit(X, 3)
        with pytest.raises(ValueError):
            pca_transform(model, X, whiten=True)

    def test_does_not_modify_its_inputs(self):
        X = correlated(16)
        model = pca_fit(X, 2)
        snapshot = X.copy(), model.components.copy(), model.mean.copy()
        scores = pca_transform(model, X, whiten=True)
        scores_copy = scores.copy()
        pca_inverse_transform(model, scores, whiten=True)
        np.testing.assert_array_equal(X, snapshot[0])
        np.testing.assert_array_equal(model.components, snapshot[1])
        np.testing.assert_array_equal(model.mean, snapshot[2])
        np.testing.assert_array_equal(scores, scores_copy)


class TestChooseK:
    @pytest.mark.parametrize("target, want", [(0.5, 1), (0.9, 3), (0.95, 4), (1.0, 4)])
    def test_smallest_k_reaching_the_target(self, target, want):
        assert n_components_for_ratio([0.5, 0.3, 0.1, 0.1], target) == want

    def test_tolerates_rounding_at_one(self):
        ratio = pca_fit(correlated(17, d=7)).explained_variance_ratio
        assert n_components_for_ratio(ratio, 1.0) <= 7

    @pytest.mark.parametrize("ratio, target", [([0.5, 0.3], 0.9), ([0.5, 0.5], 0.0), ([0.5, 0.5], 1.2), ([], 0.5)])
    def test_rejects_unreachable_or_invalid_targets(self, ratio, target):
        with pytest.raises(ValueError):
            n_components_for_ratio(ratio, target)


def reference_randomized_svd(A, k, p, q, seed):
    omega = np.random.default_rng(seed).standard_normal((A.shape[1], min(k + p, *A.shape)))
    Q = np.linalg.qr(A @ omega)[0]
    for _ in range(q):
        Q = np.linalg.qr(A @ np.linalg.qr(A.T @ Q)[0])[0]
    ub, s, vt = np.linalg.svd(Q.T @ A, full_matrices=False)
    return Q @ ub[:, :k], s[:k], vt[:k]


class TestRandomizedSVD:
    def test_follows_the_procedure(self):
        A = spectrum_matrix(18, 120, 80, 0.9 ** np.arange(60))
        u, s, vt = randomized_svd(A, 5, n_oversamples=7, n_iter=1, seed=4)
        ru, rs, rvt = reference_randomized_svd(A, 5, 7, 1, 4)
        np.testing.assert_allclose(s, rs, rtol=1e-10)
        np.testing.assert_allclose(np.abs(u.T @ ru), np.eye(5), atol=1e-8)
        np.testing.assert_allclose(np.abs(vt @ rvt.T), np.eye(5), atol=1e-8)

    def test_is_exact_on_a_matrix_of_rank_k(self):
        A = spectrum_matrix(19, 300, 100, [50.0, 20.0, 9.0, 4.0])
        u, s, vt = randomized_svd(A, 4, n_iter=0)
        np.testing.assert_allclose(s, [50.0, 20.0, 9.0, 4.0], rtol=1e-10)
        np.testing.assert_allclose((u * s) @ vt, A, atol=1e-9)

    def test_matches_the_exact_svd_with_signs_fixed(self):
        A = spectrum_matrix(20, 400, 150, 2.0 ** -np.arange(100.0))
        u, s, vt = randomized_svd(A, 8)
        eu, es, evt = np.linalg.svd(A, full_matrices=False)
        eu, evt = flip_signs(eu[:, :8], evt[:8])
        np.testing.assert_allclose(s, es[:8], rtol=1e-8)
        np.testing.assert_allclose(vt, evt, atol=1e-6)
        np.testing.assert_allclose(u, eu, atol=1e-6)
        np.testing.assert_allclose(u.T @ u, np.eye(8), atol=1e-10)

    def test_power_iterations_help_on_a_flat_spectrum(self):
        A = spectrum_matrix(21, 500, 300, 1.0 / np.sqrt(np.arange(1.0, 301.0)))
        best = np.sqrt(np.sum(np.linalg.svd(A, compute_uv=False)[10:] ** 2))
        errors = []
        for q in (0, 1, 3):
            u, s, vt = randomized_svd(A, 10, n_iter=q, seed=1)
            errors.append(np.linalg.norm(A - (u * s) @ vt))
        assert errors[0] > errors[1] > errors[2] >= best
        assert errors[2] < 1.02 * best

    def test_same_seed_same_result(self):
        A = spectrum_matrix(22, 60, 40, 0.8 ** np.arange(30))
        first, second = randomized_svd(A, 3, seed=9), randomized_svd(A, 3, seed=9)
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_does_not_modify_its_input(self):
        A = spectrum_matrix(23, 50, 30, 0.7 ** np.arange(20))
        copy = A.copy()
        randomized_svd(A, 3)
        np.testing.assert_array_equal(A, copy)

    @pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": 31}, {"k": 3, "n_oversamples": -1}, {"k": 3, "n_iter": -1}])
    def test_rejects_bad_parameters(self, kwargs):
        with pytest.raises(ValueError):
            randomized_svd(np.ones((40, 30)), **kwargs)


BANNED = {"eig", "eigh", "eigvals", "eigvalsh", "cov", "corrcoef"}


def test_an_all_zero_row_keeps_its_sign():
    U = np.arange(6.0).reshape(3, 2) + 1.0
    Vt = np.array([[0.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    u2, vt2 = flip_signs(U, Vt)
    np.testing.assert_array_equal(u2, U * [1.0, -1.0])
    np.testing.assert_array_equal(vt2, [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_rejects_constant_columns_that_do_not_cancel_exactly():
    with pytest.raises(ValueError):
        pca_fit(np.full((7, 3), 0.1))


def test_whitening_tolerance_is_relative_to_the_largest_variance():
    X = correlated(24) * 1e-7  # every variance is tiny, none is negligible next to the largest
    model = pca_fit(X, 3)
    cov = np.cov(pca_transform(model, X, whiten=True), rowvar=False)
    np.testing.assert_allclose(cov, np.eye(3), atol=1e-8)


@pytest.mark.parametrize(
    "ratio, target", [([0.6, -0.1, 0.5], 0.55), ([1.0, np.nan], 0.5), ([[0.5, 0.5]], 0.5), ([0.5, np.inf], 0.4)]
)
def test_choose_k_rejects_invalid_ratios(ratio, target):
    with pytest.raises(ValueError):
        n_components_for_ratio(ratio, target)


def test_uses_neither_eigendecompositions_nor_covariance_matrices():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "pca.py").read_text(encoding="utf-8"))
    used = set()
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.ImportFrom):
            used.update(alias.name for alias in node.names)
            modules.add((node.module or "").split(".")[0])
        elif isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
    assert not BANNED & used, f"do not use {sorted(BANNED & used)}"
    assert modules <= {"__future__", "dataclasses", "numpy", "typing"}, f"do not import {sorted(modules)}"
