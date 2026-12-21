import ast
import inspect

import numpy as np
import pytest
import splitk
from splitk import batch_invariant_matmul, heuristic_splits, library_matmul, splitk_matmul

RNG = np.random.default_rng(17)
K, N = 512, 96
W = (RNG.standard_normal((K, N)) / np.sqrt(K)).astype(np.float32)
ROWS = RNG.standard_normal((32, K)).astype(np.float32)


def exact(x):
    return x.astype(np.float64) @ W.astype(np.float64)


@pytest.mark.parametrize("n_splits", [1, 2, 3, 8, 16, K])
def test_splitk_matmul_is_accurate_and_float32(n_splits):
    got = splitk_matmul(ROWS[:5], W, n_splits)
    assert got.dtype == np.float32 and got.shape == (5, N)
    np.testing.assert_allclose(got, exact(ROWS[:5]), atol=2e-5)


def test_different_chunk_counts_change_the_last_bits():
    results = [splitk_matmul(ROWS[:4], W, n) for n in (1, 2, 4, 16)]
    for other in results[1:]:
        assert np.mean(other != results[0]) > 0.3


def test_one_chunk_adds_the_partial_in_a_single_step():
    one = splitk_matmul(ROWS[:3], W, 1)
    reference = (ROWS[:3, None, :] * W.T[None, :, :]).sum(axis=-1, dtype=np.float32)
    np.testing.assert_array_equal(one, reference)


def test_invalid_chunk_counts():
    for n in (0, -1, K + 1):
        with pytest.raises(ValueError):
            splitk_matmul(ROWS[:1], W, n)


def test_library_follows_the_heuristic_and_is_batch_dependent():
    np.testing.assert_array_equal(library_matmul(ROWS[:2], W), splitk_matmul(ROWS[:2], W, heuristic_splits(2)))
    alone = library_matmul(ROWS[:1], W)[0]
    together = library_matmul(ROWS[:16], W)[0]
    assert np.any(alone != together)


def test_batch_invariant_rows_are_bitwise_identical_in_any_batch():
    alone = [batch_invariant_matmul(ROWS[i : i + 1], W)[0] for i in range(8)]
    for size in (1, 2, 3, 5, 8, 16, 32):
        batch = batch_invariant_matmul(ROWS[:size], W)
        for i in range(min(size, 8)):
            np.testing.assert_array_equal(batch[i], alone[i])
    shuffled = batch_invariant_matmul(ROWS[[7, 3, 0, 12]], W)
    np.testing.assert_array_equal(shuffled[2], alone[0])
    np.testing.assert_array_equal(shuffled[0], alone[7])


def test_batch_invariant_is_accurate_and_float32():
    got = batch_invariant_matmul(ROWS, W)
    assert got.dtype == np.float32 and got.shape == (32, N)
    np.testing.assert_allclose(got, exact(ROWS), atol=2e-5)


def test_no_blas_and_no_float64():
    tree = ast.parse(inspect.getsource(splitk))
    banned = {"matmul", "dot", "einsum", "tensordot", "inner", "vdot", "float64", "double", "longdouble", "fsum"}
    banned_dtypes = {"f8", "d", "<f8", "float64", "double", "float"}
    for node in ast.walk(tree):
        assert not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.MatMult), "use of @"
        if isinstance(node, ast.Attribute):
            assert node.attr not in banned, f"np.{node.attr} is not allowed"
        if isinstance(node, ast.Name):
            assert node.id not in banned | {"float"}, f"{node.id} is not allowed"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in banned_dtypes, f"dtype {node.value!r} is not allowed"
