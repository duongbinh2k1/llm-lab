import numpy as np
from batch_softmax import softmax

EXPECTED_PAIR = [0.26894142, 0.73105858]  # softmax([0, 1])


def test_single_row_still_works():
    got = softmax(np.array([1000.0, 1001.0]))
    assert np.allclose(got, EXPECTED_PAIR), f"softmax([1000, 1001]) should be ≈ {EXPECTED_PAIR}, got {got}"


def test_rows_with_very_different_scales():
    batch = np.array([[1000.0, 1001.0], [-1000.0, -999.0]])
    got = softmax(batch)
    assert np.all(np.isfinite(got)), f"no row may contain nan; got {got.tolist()}"
    assert np.allclose(got, [EXPECTED_PAIR, EXPECTED_PAIR]), (
        f"both rows should be ≈ {EXPECTED_PAIR}, got {got.tolist()}"
    )


def test_wide_spread_inside_one_row():
    """Shifting by anything other than the row max (e.g. the min) overflows here."""
    got = softmax(np.array([[0.0, 1000.0]]))
    assert np.all(np.isfinite(got)), f"softmax([0, 1000]) must not overflow, got {got.tolist()}"
    assert np.allclose(got, [[0.0, 1.0]]), f"softmax([0, 1000]) should be ≈ [0, 1], got {got.tolist()}"


def test_each_row_is_independent_of_the_others():
    rng = np.random.default_rng(0)
    batch = rng.normal(size=(6, 10)) + rng.uniform(-2000, 2000, size=(6, 1))
    together = softmax(batch)
    for i, row in enumerate(batch):
        alone = softmax(row)
        assert np.allclose(together[i], alone), f"row {i} differs when computed inside the batch vs alone"


def test_works_along_axis_zero():
    batch = np.array([[1000.0, -1000.0], [1001.0, -999.0]])
    got = softmax(batch, axis=0)
    expected = np.array([EXPECTED_PAIR, EXPECTED_PAIR]).T
    assert np.allclose(got, expected), f"softmax(x, axis=0) should normalize each column; got {got.tolist()}"


def test_does_not_modify_its_input():
    batch = np.array([[1.0, 2.0], [3.0, 4.0]])
    softmax(batch)
    assert np.array_equal(batch, [[1.0, 2.0], [3.0, 4.0]]), "the input array was modified in place"
