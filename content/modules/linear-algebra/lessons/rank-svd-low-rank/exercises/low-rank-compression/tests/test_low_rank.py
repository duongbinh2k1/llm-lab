import tracemalloc

import numpy as np
import pytest
from low_rank import lora_param_count, rank_for_energy, relative_error, truncated_svd


def matrix_with_spectrum(singular_values, m, n, seed):
    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.normal(size=(m, len(singular_values))))
    v, _ = np.linalg.qr(rng.normal(size=(n, len(singular_values))))
    return (u * np.asarray(singular_values)) @ v.T


def test_truncated_svd_by_hand():
    w = np.diag([5.0, 3.0, 1.0])
    a, b = truncated_svd(w, 2)
    assert a.shape == (3, 2) and b.shape == (2, 3), f"rank 2 of a 3 x 3 matrix: (3, 2) and (2, 3), got {a.shape}, {b.shape}"
    assert np.allclose(a @ b, np.diag([5.0, 3.0, 0.0])), f"keeping the 2 largest singular values gives diag(5, 3, 0), got {a @ b}"


def test_truncated_svd_recovers_a_low_rank_matrix_exactly():
    w = matrix_with_spectrum([9.0, 4.0, 2.0], 30, 20, seed=0)
    a, b = truncated_svd(w, 3)
    assert np.allclose(a @ b, w), "a rank-3 matrix is reproduced exactly by its rank-3 truncation"


def test_truncated_svd_matches_eckart_young():
    s = np.array([10.0, 6.0, 3.0, 1.0, 0.5])
    w = matrix_with_spectrum(s, 40, 25, seed=1)
    for rank in (1, 2, 4):
        a, b = truncated_svd(w, rank)
        error = np.linalg.norm(w - a @ b)
        expected = np.sqrt((s[rank:] ** 2).sum())
        assert error == pytest.approx(expected, rel=1e-9), (
            f"rank {rank}: the error must be sqrt(sum of the dropped sigma^2) = {expected:.6f}, got {error:.6f}"
        )


def test_truncated_svd_beats_other_rank_k_approximations():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(30, 30))
    a, b = truncated_svd(w, 5)
    best = np.linalg.norm(w - a @ b)
    for _ in range(20):
        q, _ = np.linalg.qr(rng.normal(size=(30, 5)))
        other = np.linalg.norm(w - q @ (q.T @ w))  # projection onto a random 5-dimensional column space
        assert best <= other + 1e-9, "no other rank-5 approximation can be closer than the truncated SVD"


def test_truncated_svd_keeps_float32():
    w = np.random.default_rng(3).normal(size=(8, 6)).astype(np.float32)
    a, b = truncated_svd(w, 2)
    assert a.dtype == np.float32 and b.dtype == np.float32, f"float32 in, float32 out: got {a.dtype}, {b.dtype}"


def test_truncated_svd_uses_the_thin_decomposition():
    w = np.random.default_rng(4).normal(size=(4000, 40))
    tracemalloc.start()
    try:
        truncated_svd(w, 10)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20e6, (
        f"peak memory {peak / 1e6:.0f} MB for a 4000 x 40 matrix: a full U alone is 4000 x 4000 x 8 = 128 MB; "
        "pass full_matrices=False"
    )


def test_truncated_svd_at_full_rank_is_exact():
    rng = np.random.default_rng(5)
    for shape in ((3, 5), (6, 2)):
        w = rng.normal(size=shape)
        a, b = truncated_svd(w, min(shape))
        assert np.allclose(a @ b, w), f"rank min(m, n) = {min(shape)} of a {shape} matrix reproduces it exactly"


def test_truncated_svd_rejects_bad_input():
    for rank in (0, 4):
        with pytest.raises(ValueError):
            truncated_svd(np.ones((3, 5)), rank)
    for w in (np.ones(5), np.ones((2, 3, 4))):
        with pytest.raises(ValueError):
            truncated_svd(w, 1)


def test_rank_for_energy_by_hand():
    s = np.array([3.0, 2.0, 1.0, 1.0])  # energy 9, 4, 1, 1: total 15
    assert rank_for_energy(s, 0.5) == 1, "9 / 15 = 60% already covers half"
    assert rank_for_energy(s, 0.6) == 1, "exactly 60% counts: at least the fraction"
    assert rank_for_energy(s, 0.8) == 2, "13 / 15 = 87% needs 2 values"
    assert rank_for_energy(s, 0.9) == 3, "14 / 15 = 93% needs 3"
    assert rank_for_energy(s, 1.0) == 4, "all the energy needs all 4"


def test_rank_for_energy_full_energy_never_overshoots():
    s = np.linspace(1.0, 0.1, 1000) ** 3
    assert rank_for_energy(s, 1.0) <= 1000, "rounding in a long cumulative sum must not return more than len(s)"


def test_rank_for_energy_squares_the_values():
    s = np.array([2.0, 1.0, 1.0, 1.0, 1.0])  # values sum to 6, squares to 8
    assert rank_for_energy(s, 0.5) == 1, "energy is sigma^2: 4 / 8 = 50%, not 2 / 6"


def test_rank_for_energy_of_nothing_is_zero():
    assert rank_for_energy(np.zeros(3), 0.5) == 0, "a zero matrix needs rank 0"
    assert rank_for_energy(np.array([]), 0.5) == 0, "an empty spectrum needs rank 0"
    assert rank_for_energy(np.array([3.0, 0.0, 0.0]), 1.0) == 1, "trailing zeros add no energy"


def test_rank_for_energy_rejects_bad_fraction():
    for fraction in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            rank_for_energy(np.ones(3), fraction)


def test_relative_error():
    s = np.array([3.0, 2.0, 1.0, 1.0])
    assert relative_error(s, 2) == pytest.approx(np.sqrt(2 / 15)), "dropping 1 and 1 leaves sqrt(2 / 15)"
    assert relative_error(s, 4) == 0.0, "keeping everything is exact"
    assert relative_error(s, 0) == pytest.approx(1.0), "keeping nothing loses everything"


def test_lora_param_count():
    assert lora_param_count(4096, 4096, 16) == 131_072, "16 x (4096 + 4096)"
    assert lora_param_count(11008, 4096, 8) == 8 * (11008 + 4096)
