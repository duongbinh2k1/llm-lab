import time
import tracemalloc

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from vectorized import padding_mask, pairwise_sq_dists, rolling_mean, segment_sum, topk


def best_time(f, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


def peak_bytes(f):
    tracemalloc.start()
    try:
        f()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# pairwise_sq_dists


def test_pairwise_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(30, 7)), rng.normal(size=(20, 7))
    brute = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    got = pairwise_sq_dists(a, b)
    assert got.shape == (30, 20) and got.dtype == np.float64
    assert np.allclose(got, brute, rtol=1e-10, atol=1e-10)


def test_pairwise_is_never_negative():
    x = np.random.default_rng(1).random((50, 128)) + 1000.0  # ‖x‖² ≈ 1.3e8: cancellation leaves ±1e-7 on the diagonal
    got = pairwise_sq_dists(x, x)
    assert np.all(got >= 0.0), "clamp at 0: a squared distance cannot be negative"
    assert np.all(np.abs(np.diag(got)) < 1e-4)


def test_pairwise_never_builds_the_n_m_d_temporary():
    rng = np.random.default_rng(2)
    a, b = rng.random((400, 256)), rng.random((600, 256))
    peak = peak_bytes(lambda: pairwise_sq_dists(a, b))
    output = 400 * 600 * 8
    assert peak < 4 * output, f"peak {peak / 1e6:.0f} MB; the (n, m, d) difference array alone would be 491 MB"


def test_pairwise_returns_float64_for_float32_input():
    rng = np.random.default_rng(7)
    a, b = rng.random((40, 16)).astype(np.float32) + 300.0, rng.random((30, 16)).astype(np.float32) + 300.0
    got = pairwise_sq_dists(a, b)
    exact = ((a.astype(np.float64)[:, None, :] - b.astype(np.float64)[None, :, :]) ** 2).sum(-1)
    assert got.dtype == np.float64, "compute and return float64"
    assert np.allclose(got, exact, rtol=1e-6, atol=1e-6), "float32 cancellation: cast to float64 before the matmul"


def test_pairwise_is_vectorized():
    rng = np.random.default_rng(8)
    a, b = rng.random((1500, 64)), rng.random((1500, 64))

    def row_loop():
        return np.stack([((b - row) ** 2).sum(axis=1) for row in a])

    loop = best_time(row_loop, repeats=1)
    mine = best_time(lambda: pairwise_sq_dists(a, b))
    assert mine < loop / 3, f"{mine * 1e3:.0f} ms vs {loop * 1e3:.0f} ms for a loop over the rows of a: use one matmul"


def test_pairwise_validates_shapes():
    for a, b in ((np.zeros((3, 4)), np.zeros((3, 5))), (np.zeros(3), np.zeros((3, 3)))):
        with pytest.raises(ValueError):
            pairwise_sq_dists(a, b)


# topk


def test_topk_by_hand():
    values, indices = topk(np.array([3.0, 1.0, 4.0, 1.5, 5.0, 9.0, 2.0, 6.0]), 3)
    assert values.tolist() == [9.0, 6.0, 5.0] and indices.tolist() == [5, 7, 4]


def test_topk_matches_a_full_sort_along_the_last_axis():
    x = np.random.default_rng(3).random((4, 5, 300))
    for k in (1, 17, 300):
        values, indices = topk(x, k)
        expected = np.argsort(-x, axis=-1)[..., :k]
        assert indices.shape == (4, 5, k) and np.array_equal(indices, expected)
        assert np.array_equal(values, np.take_along_axis(x, expected, axis=-1))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint32, np.int64])
def test_topk_integer_dtypes(dtype):
    info = np.iinfo(dtype)
    x = np.array([[0, 5, info.max, 3, info.min, 1], [info.min, info.max, 2, 0, 7, 4]], dtype=dtype)
    for k in (4, 6):  # with k = 6 the top k includes 0 and the minimum, which negation maps onto themselves
        values, indices = topk(x, k)
        assert values.dtype == dtype
        expected = np.sort(x, axis=-1)[:, ::-1][:, :k]
        assert np.array_equal(values, expected), "negating unsigned or minimum ints wraps around"
        assert np.array_equal(np.take_along_axis(x, indices, axis=-1), values)


def test_topk_with_ties_returns_the_right_values():
    x = np.array([2, 7, 7, 1, 7, 3])
    values, indices = topk(x, 3)
    assert values.tolist() == [7, 7, 7] and sorted(indices.tolist()) == [1, 2, 4]


def test_topk_does_not_sort_everything():
    x = np.random.default_rng(4).random((64, 50_000))
    full_sort = best_time(lambda: np.argsort(x, axis=-1))
    mine = best_time(lambda: topk(x, 50))
    assert mine < 0.5 * full_sort, (
        f"{mine * 1e3:.0f} ms vs {full_sort * 1e3:.0f} ms for a full argsort: partition first (np.argpartition)"
    )


def test_topk_validates_k():
    for k in (0, 6):
        with pytest.raises(ValueError):
            topk(np.zeros(5), k)
    with pytest.raises(ValueError):
        topk(np.float64(3.0), 1)


# segment_sum


def test_segment_sum_matches_a_loop_with_repeated_ids():
    rng = np.random.default_rng(5)
    values, ids = rng.normal(size=(500, 3)), rng.integers(0, 40, 500)
    expected = np.zeros((45, 3))
    for v, s in zip(values, ids):
        expected[s] += v
    got = segment_sum(values, ids, 45)
    assert got.shape == (45, 3) and np.allclose(got, expected), "out[ids] += values drops repeated ids: use np.add.at"
    assert got.dtype == np.float64
    assert np.all(got[40:] == 0.0), "segments with no rows are 0"


def test_segment_sum_one_dimensional_and_integer_values():
    got = segment_sum(np.array([1, 2, 3, 4]), np.array([1, 1, 0, 1]), 3)
    assert got.tolist() == [3, 7, 0] and got.shape == (3,) and got.dtype == np.float64
    small = segment_sum(np.full(3, 0.1, dtype=np.float32), np.array([0, 0, 0]), 1)
    assert small.dtype == np.float64, "accumulate float32 values in float64"


def test_segment_sum_is_vectorized():
    rng = np.random.default_rng(6)
    values, ids = rng.random((200_000, 8)), rng.integers(0, 1000, 200_000)

    def python_loop():
        out = np.zeros((1000, 8))
        for i in range(values.shape[0]):
            out[ids[i]] += values[i]

    loop = best_time(python_loop, repeats=1)
    mine = best_time(lambda: segment_sum(values, ids, 1000))
    assert mine < loop / 3, f"{mine * 1e3:.0f} ms vs {loop * 1e3:.0f} ms for a Python loop over rows"


def test_segment_sum_validates():
    for ids in (np.array([0, 3]), np.array([-1, 0]), np.array([0])):
        with pytest.raises(ValueError):
            segment_sum(np.ones((2, 2)), ids, 3)


# padding_mask


def test_padding_mask():
    mask = padding_mask(np.array([2, 0, 3]))
    assert mask.dtype == np.bool_
    assert mask.astype(int).tolist() == [[1, 1, 0], [0, 0, 0], [1, 1, 1]]
    assert padding_mask(np.array([1, 2]), max_len=4).astype(int).tolist() == [[1, 0, 0, 0], [1, 1, 0, 0]]


def test_padding_mask_validates():
    for lengths, max_len in ((np.array([5]), 4), (np.array([-1, 2]), None), (np.array([[1]]), None)):
        with pytest.raises(ValueError):
            padding_mask(lengths, max_len)


# rolling_mean


def test_rolling_mean_matches_windows():
    x = np.random.default_rng(7).normal(size=1000)
    for window in (1, 7, 1000):
        expected = sliding_window_view(x, window).mean(axis=1)
        assert np.allclose(rolling_mean(x, window), expected, rtol=1e-12, atol=1e-12)


def test_rolling_mean_accumulates_in_float64():
    x = (np.random.default_rng(8).random(100_000) + 1e6).astype(np.float32)
    expected = sliding_window_view(x.astype(np.float64), 64).mean(axis=1)
    got = rolling_mean(x, 64)
    assert np.abs(got - expected).max() < 1e-3, "a float32 running sum of numbers near 1e6 is off by hundreds"


def test_rolling_mean_cost_does_not_grow_with_the_window():
    x = np.random.default_rng(9).random(2_000_000)
    small, large = best_time(lambda: rolling_mean(x, 2)), best_time(lambda: rolling_mean(x, 4096))
    assert large < 3 * small + 0.005, f"window 4096: {large * 1e3:.1f} ms vs window 2: {small * 1e3:.1f} ms"


def test_rolling_mean_validates():
    for x, window in ((np.zeros(3), 4), (np.zeros(3), 0), (np.zeros((2, 2)), 1)):
        with pytest.raises(ValueError):
            rolling_mean(x, window)
