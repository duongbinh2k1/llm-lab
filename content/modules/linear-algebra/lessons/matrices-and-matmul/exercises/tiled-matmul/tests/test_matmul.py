import numpy as np
import pytest
from matmul import MatmulCost, linear, matmul_cost, tiled_matmul


class RecordingArray(np.ndarray):
    """An array that remembers the shapes of every matmul it takes part in (slices stay RecordingArray)."""

    products: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc is np.matmul:
            RecordingArray.products.append(tuple(np.shape(x) for x in inputs))
        plain = [x.view(np.ndarray) if isinstance(x, RecordingArray) else x for x in inputs]
        if "out" in kwargs:
            kwargs["out"] = tuple(o.view(np.ndarray) if isinstance(o, RecordingArray) else o for o in kwargs["out"])
        return getattr(ufunc, method)(*plain, **kwargs)


def test_linear_uses_the_out_in_weight_layout():
    x = np.array([[1.0, 2.0, 3.0]])
    weight = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])  # 2 outputs, 3 inputs
    got = linear(x, weight, np.array([10.0, 20.0]))
    assert got.tolist() == [[11.0, 25.0]], f"y = x W^T + b should be [[11, 25]], got {got.tolist()}"


def test_linear_handles_leading_batch_dimensions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 5, 8))  # batch 2, 5 tokens, 8 features
    weight = rng.normal(size=(3, 8))
    got = linear(x, weight)
    assert got.shape == (2, 5, 3), f"(2, 5, 8) through an (out=3, in=8) layer gives (2, 5, 3), got {got.shape}"
    assert np.allclose(got[1, 4], weight @ x[1, 4]), "each token's output is W x for that token"


def test_linear_rejects_a_feature_mismatch():
    with pytest.raises(ValueError):
        linear(np.ones((4, 3)), np.ones((3, 4)))


def test_matmul_cost_by_hand():
    got = matmul_cost(2, 3, 4, 4)
    assert isinstance(got, MatmulCost)
    assert isinstance(got.flops, int) and isinstance(got.bytes, int), "flops and bytes are whole numbers (int)"
    assert got.flops == 48, f"(2, 3) @ (3, 4): 8 outputs, each 3 multiplies and 3 adds = 48 flops, got {got.flops}"
    assert got.bytes == (6 + 12 + 8) * 4, f"6 + 12 + 8 float32 elements = 104 bytes, got {got.bytes}"
    assert got.intensity == pytest.approx(48 / 104)


def test_matmul_cost_square_and_matvec():
    square = matmul_cost(4096, 4096, 4096, 2)
    matvec = matmul_cost(4096, 4096, 1, 2)
    assert square.intensity == pytest.approx(4096 / 3), "a square bf16 matmul does n / 3 flops per byte"
    assert matvec.intensity < 1.0, f"a matrix-vector product does under 1 flop per byte, got {matvec.intensity:.2f}"


@pytest.mark.parametrize(("m", "k", "n", "tile"), [(8, 8, 8, 4), (7, 13, 5, 4), (33, 17, 29, 8), (3, 4, 5, 64), (1, 9, 1, 2)])
def test_tiled_matmul_matches_numpy(m, k, n, tile):
    rng = np.random.default_rng(m * 100 + n)
    a = rng.normal(size=(m, k))
    b = rng.normal(size=(k, n))
    got = tiled_matmul(a, b, tile)
    assert got.shape == (m, n), f"({m}, {k}) @ ({k}, {n}) gives ({m}, {n}), got {got.shape}"
    assert np.allclose(got, a @ b), f"tile={tile}: the result differs from a @ b (check the edges that are not full tiles)"


def test_tiled_matmul_only_multiplies_tiles():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(20, 12)).view(RecordingArray)
    b = rng.normal(size=(12, 10)).view(RecordingArray)
    RecordingArray.products = []
    got = tiled_matmul(a, b, 4)
    assert np.allclose(np.asarray(got), np.asarray(a) @ np.asarray(b))
    shapes = RecordingArray.products
    assert shapes, (
        "no matrix product was seen: multiply slices of the arrays you were given with the @ operator (np.matmul); "
        "converting them first (np.asarray, np.pad, np.ascontiguousarray) or using np.dot hides the products from the test"
    )
    too_big = [s for s in shapes if max(max(x) for x in s) > 4]
    assert not too_big, f"every product must be between tiles of at most 4 x 4, but saw shapes {too_big[0]}"
    assert len(shapes) == 5 * 3 * 3, f"5 x 3 tiles of C, each summing 3 tile products: 45 products, got {len(shapes)}"


def test_tiled_matmul_keeps_float32():
    a = np.ones((6, 6), dtype=np.float32)
    got = tiled_matmul(a, a, 4)
    assert got.dtype == np.float32, f"float32 in must give float32 out, got {got.dtype}"
    assert np.all(got == 6.0)


def test_tiled_matmul_rejects_bad_input():
    with pytest.raises(ValueError):
        tiled_matmul(np.ones((2, 3)), np.ones((2, 3)), 2)
    for tile in (0, -1):
        with pytest.raises(ValueError):
            tiled_matmul(np.ones((2, 2)), np.ones((2, 2)), tile)
    with pytest.raises(ValueError):
        tiled_matmul(np.ones((2, 2, 2)), np.ones((2, 2)), 2)
