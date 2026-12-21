import time

import numpy as np
import pytest
from retrieval import cosine_similarity, normalize_rows, project_out, top_k


def test_normalize_rows_by_hand():
    got = normalize_rows(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(got, [[0.6, 0.8], [0.0, 1.0]]), f"[[3, 4], [0, 2]] normalizes to [[0.6, 0.8], [0, 1]], got {got}"


def test_normalize_rows_leaves_zero_rows_at_zero():
    got = normalize_rows(np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 2.0]]))
    assert np.all(np.isfinite(got)), f"a zero row must not become nan (0 / 0), got {got}"
    assert np.allclose(got[0], 0.0) and np.allclose(got[1], [1 / 3, 2 / 3, 2 / 3]), f"got {got}"


def test_normalize_rows_honours_eps():
    got = normalize_rows(np.array([[1e-7, 0.0], [1e-5, 0.0]]), eps=1e-6)
    assert np.allclose(got, [[0.0, 0.0], [1.0, 0.0]]), (
        f"with eps=1e-6, a row of norm 1e-7 becomes zeros and a row of norm 1e-5 is normalized, got {got.tolist()}"
    )


def test_normalize_rows_accepts_integers():
    got = normalize_rows(np.array([[3, 4]]))
    assert np.allclose(got, [[0.6, 0.8]]), f"integer [[3, 4]] normalizes to [[0.6, 0.8]], got {got.tolist()}"
    assert np.allclose(cosine_similarity(np.array([[3, 4]]), np.array([[6, 8]])), 1.0), "same direction: cosine 1"


def test_normalize_rows_keeps_dtype_and_input():
    x = np.array([[1.0, 1.0]], dtype=np.float32)
    before = x.copy()
    got = normalize_rows(x)
    assert got.dtype == np.float32, f"float32 in must give float32 out, got {got.dtype}"
    assert np.array_equal(x, before), "normalize_rows must not modify its input"


def test_cosine_similarity_by_hand():
    a = np.array([[1.0, 2.0, 2.0]])
    b = np.array([[2.0, 0.0, 1.0], [-1.0, -2.0, -2.0], [2.0, -1.0, 0.0]])
    got = cosine_similarity(a, b)
    expected = [[4 / (3 * np.sqrt(5)), -1.0, 0.0]]
    assert got.shape == (1, 3), f"(1, 3) and (3, 3) inputs give a (1, 3) matrix, got shape {got.shape}"
    assert np.allclose(got, expected), f"expected {expected}, got {got}"


def test_cosine_similarity_ignores_length_and_handles_zero_rows():
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    b = np.array([[100.0, 0.0], [0.0, 3.0]])
    got = cosine_similarity(a, b)
    assert np.allclose(got, [[1.0, 0.0], [0.0, 0.0]]), f"length must not matter, and a zero row gives 0: got {got}"


def test_cosine_similarity_matches_a_loop_on_random_data():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(7, 16))
    b = rng.normal(size=(11, 16)) * rng.uniform(0.1, 10.0, size=(11, 1))
    expected = np.array([[x @ y / np.linalg.norm(x) / np.linalg.norm(y) for y in b] for x in a])
    assert np.allclose(cosine_similarity(a, b), expected)


def test_cosine_similarity_rejects_mismatched_dimensions():
    with pytest.raises(ValueError):
        cosine_similarity(np.ones((2, 3)), np.ones((2, 4)))


def test_top_k_by_hand():
    scores = np.array([[0.1, 0.9, 0.3, 0.7], [5.0, -1.0, 2.0, 4.0]])
    got = top_k(scores, 2)
    assert got.tolist() == [[1, 3], [0, 3]], f"expected the best 2 per row, best first: [[1, 3], [0, 3]], got {got}"


def test_top_k_matches_a_full_sort():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(20, 500))
    for k in (1, 5, 500):
        got = top_k(scores, k)
        assert got.shape == (20, k), f"top_k(scores, {k}) has shape (20, {k}), got {got.shape}"
        chosen = np.take_along_axis(scores, got, axis=1)
        best = -np.sort(-scores, axis=1)[:, :k]
        assert np.allclose(chosen, best), f"k={k}: the chosen scores, in order, must be the k largest, best first"


def test_top_k_rejects_bad_k():
    for k in (0, 5):
        with pytest.raises(ValueError):
            top_k(np.ones((2, 4)), k)


def test_top_k_does_not_sort_every_row():
    """Selecting 10 of 200000 needs a partial selection (np.argpartition), not a sort of all the scores.

    argpartition is about 9 times faster here; the limit leaves room for CPUs where NumPy's argsort is vectorized.
    """
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(32, 200_000)).astype(np.float32)

    def best_of(f):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            f()
            times.append(time.perf_counter() - start)
        return min(times)

    full_sort = best_of(lambda: np.argsort(-scores, axis=1)[:, :10])
    mine = best_of(lambda: top_k(scores, 10))
    assert mine < 0.75 * full_sort, (
        f"top_k took {mine * 1e3:.0f} ms, a full argsort {full_sort * 1e3:.0f} ms: select the k best with "
        "np.argpartition, then sort only those k"
    )


def test_project_out_leaves_an_orthogonal_remainder():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(50, 8))
    direction = rng.normal(size=8) * 3.0
    got = project_out(x, direction)
    assert np.allclose(got @ direction, 0.0, atol=1e-9), "every row must be orthogonal to direction afterwards"
    assert np.allclose(project_out(got, direction), got), "projecting out twice changes nothing"
    assert np.allclose(project_out(np.array([[3.0, 4.0]]), np.array([0.0, 2.0])), [[3.0, 0.0]]), (
        "removing the y direction from [3, 4] leaves [3, 0]"
    )
