import ast
import inspect

import numpy as np
import pytest
import views
from numpy.lib.stride_tricks import as_strided, sliding_window_view
from views import broadcast_view, contiguous_strides, reshape_strides, sliding_windows


def factorizations(total, max_dims=4):
    out = []

    def rec(rest, current):
        if current and rest == 1:
            out.append(tuple(current))
        if len(current) == max_dims:
            return
        for d in range(1, rest + 1):
            if rest % d == 0:
                rec(rest // d, [*current, d])

    rec(total, [])
    return out


def random_strided_arrays(seed, count):
    """Slices with positive and negative steps, broadcast (stride 0) axes and transposes of a fresh array."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        ndim = int(rng.integers(1, 5))
        shape = [int(s) for s in rng.integers(1, 5, ndim)]
        steps = [int(s) for s in rng.choice([-2, -1, 1, 1, 2], ndim)]
        full = [s * abs(st) for s, st in zip(shape, steps)]
        x = np.arange(int(np.prod(full)), dtype=np.int32).reshape(full)
        x = x[tuple(slice(None, None, st) for st in steps)]
        if rng.random() < 0.25:  # stretch one axis with stride 0, as np.broadcast_to does
            axis = int(rng.integers(ndim))
            x = np.broadcast_to(x.take([0], axis=axis), x.shape)
        yield x.transpose(rng.permutation(ndim)), rng


@pytest.mark.parametrize("shape", [(2, 3, 4), (5,), (1, 7, 1), (3, 1, 2, 2)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_contiguous_strides_match_numpy(shape, order):
    for dtype in (np.int8, np.float32, np.complex128):
        expected = np.zeros(shape, dtype=dtype, order=order).strides
        assert contiguous_strides(shape, np.dtype(dtype).itemsize, order) == expected


def test_contiguous_strides_rejects_unknown_order():
    with pytest.raises(ValueError):
        contiguous_strides((2, 2), 4, "K")


def test_reshape_strides_by_hand():
    assert reshape_strides((2, 3, 4), (48, 16, 4), 4, (6, 4)) == (16, 4), "merging contiguous axes is free"
    assert reshape_strides((6, 4), (16, 4), 4, (2, 3, 2, 2)) == (48, 16, 8, 4), "splitting an axis is always free"
    assert reshape_strides((4, 3), (4, 16), 4, (12,)) is None, "a transpose cannot be flattened without a copy"
    assert reshape_strides((4, 3), (24, 4), 4, (2, 2, 3)) == (48, 24, 4), "a row slice x[::2] still splits"
    assert reshape_strides((4, 3), (24, 4), 4, (12,)) is None, "but its rows are not adjacent, so it cannot merge"


def test_reshape_strides_with_size_one_axes():
    x = np.arange(12, dtype=np.int32).reshape(3, 4)
    got = reshape_strides((3, 4), (16, 4), 4, (1, 3, 1, 4, 1))
    assert got is not None and len(got) == 5
    assert np.array_equal(as_strided(x, (1, 3, 1, 4, 1), got), x.reshape(1, 3, 1, 4, 1))
    got = reshape_strides((1, 3, 1, 4), (999, 16, 777, 4), 4, (12,))
    assert got == (4,), "the stride of a size-1 axis is irrelevant and must not block the reshape"


def test_reshape_strides_rejects_a_different_size():
    for new_shape in ((4, 2), (-2, -3)):
        with pytest.raises(ValueError):
            reshape_strides((2, 3), (12, 4), 4, new_shape)


def test_reshape_strides_of_an_empty_array():
    x = np.empty((0, 3), dtype=np.int32)
    got = reshape_strides(x.shape, x.strides, x.itemsize, (3, 0, 2))
    assert got is not None and len(got) == 3, "an empty array never needs a copy"


def test_solution_uses_stride_arithmetic_only():
    tree = ast.parse(inspect.getsource(views))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    forbidden = names & {"reshape", "broadcast_to", "sliding_window_view", "broadcast_arrays"}
    assert not forbidden, f"build the views with as_strided, not {sorted(forbidden)}"


def test_reshape_strides_agree_with_numpy():
    checked = copies = 0
    for x, rng in random_strided_arrays(seed=0, count=600):
        shapes = factorizations(x.size)
        for new_shape in (shapes[i] for i in rng.permutation(len(shapes))[:8]):
            got = reshape_strides(x.shape, x.strides, x.itemsize, new_shape)
            try:
                expected = np.reshape(x, new_shape, copy=False)
            except ValueError:
                expected = None
            context = f"shape {x.shape}, strides {x.strides} -> {new_shape}: got {got}"
            if expected is None:
                assert got is None, f"{context}, but NumPy needs a copy"
                copies += 1
            else:
                assert got is not None, f"{context}, but NumPy can make a view"
                assert np.array_equal(as_strided(x, new_shape, got), expected), f"{context} reads the wrong elements"
            checked += 1
    assert checked > 3000 and copies > 500


def test_broadcast_view_matches_numpy_and_copies_nothing():
    x = np.arange(12.0).reshape(3, 1, 4)[:, :, ::2]
    view = broadcast_view(x, (5, 3, 6, 2))
    assert np.array_equal(view, np.broadcast_to(x, (5, 3, 6, 2)))
    assert view.strides == (0, x.strides[0], 0, x.strides[2])
    assert np.shares_memory(view, x) and not view.flags.writeable, "a broadcast view must be read-only"


def test_broadcast_view_rejects_incompatible_shapes():
    for shape in ((3, 5), (4,), (2, 3, 3)):
        with pytest.raises(ValueError):
            broadcast_view(np.zeros((3, 4)), shape)


@pytest.mark.parametrize(("window", "step"), [(1, 1), (4, 1), (4, 3), (10, 7), (20, 1)])
def test_sliding_windows_match_numpy(window, step):
    x = np.arange(60, dtype=np.float32)[::3]  # non-contiguous input, 20 elements
    got = sliding_windows(x, window, step)
    expected = sliding_window_view(x, window)[::step]
    assert got.shape == expected.shape and np.array_equal(got, expected)
    assert np.shares_memory(got, x) and not got.flags.writeable


def test_sliding_windows_cost_no_memory():
    x = np.zeros(1_000_000, dtype=np.float32)
    w = sliding_windows(x, 512)
    assert w.shape == (999_489, 512) and w.strides == (4, 4)


def test_sliding_windows_validates():
    for args in ((np.zeros((2, 2)), 1), (np.zeros(5), 6), (np.zeros(5), 0), (np.zeros(5), 2, 0)):
        with pytest.raises(ValueError):
            sliding_windows(*args)
