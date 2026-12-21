import ast
import inspect
import time

import fp8
import numpy as np
import pytest
from fp8 import E4M3_MAX, quantize_per_channel, quantize_per_tensor, relative_error, round_to_e4m3


def e4m3_values() -> np.ndarray:
    """All non-negative finite E4M3 values, decoded from their bit patterns 0x00..0x7E."""
    out = []
    for bits in range(0x7F):
        exponent, fraction = bits >> 3, bits & 7
        out.append(fraction * 2.0**-9 if exponent == 0 else (8 + fraction) * 2.0 ** (exponent - 10))
    return np.array(out)


VALUES = e4m3_values()


def test_grid_has_the_documented_limits():
    assert VALUES[-1] == 448 and VALUES[8] == 2**-6 and VALUES[1] == 2**-9 and VALUES[57] == 1.125


def test_every_e4m3_value_is_kept_exactly():
    np.testing.assert_array_equal(round_to_e4m3(VALUES), VALUES)
    np.testing.assert_array_equal(round_to_e4m3(-VALUES[1:]), -VALUES[1:])


def test_rounds_to_the_nearest_value():
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.uniform(0, 448, 20000), np.exp2(rng.uniform(-12, 8.8, 20000))])
    nearest = VALUES[np.abs(x[:, None] - VALUES[None, :]).argmin(axis=1)]
    np.testing.assert_array_equal(round_to_e4m3(x), nearest)
    np.testing.assert_array_equal(round_to_e4m3(-x), -nearest)


def test_ties_go_to_the_even_pattern():
    midpoints = (VALUES[:-1] + VALUES[1:]) / 2
    even = np.where(np.arange(len(midpoints)) % 2 == 0, VALUES[:-1], VALUES[1:])
    np.testing.assert_array_equal(round_to_e4m3(midpoints), even)
    assert round_to_e4m3(np.array([1.0625]))[0] == 1.0  # between 1 and 1.125
    assert round_to_e4m3(np.array([1.1875]))[0] == 1.25  # between 1.125 and 1.25


def test_saturates_and_keeps_nan_and_sign():
    got = round_to_e4m3(np.array([464.0, 470.0, 1e30, np.inf, -np.inf, -500.0, np.nan, -0.0, 2.0**-11]))
    np.testing.assert_array_equal(got[:6], [448, 448, 448, 448, -448, -448])
    assert np.isnan(got[6])
    assert got[7] == 0 and np.signbit(got[7])
    assert got[8] == 0  # a quarter of the smallest subnormal rounds to zero


def test_keeps_shape_and_does_not_modify_input():
    x = np.linspace(-3, 3, 24).reshape(2, 3, 4)
    before = x.copy()
    out = round_to_e4m3(x)
    assert out.shape == x.shape
    np.testing.assert_array_equal(x, before)


def test_is_vectorized():
    x = np.random.default_rng(1).standard_normal(1_000_000)
    start = time.perf_counter()
    round_to_e4m3(x)
    assert time.perf_counter() - start < 0.3, "round_to_e4m3 must work on whole arrays, not element by element"


def test_no_fp8_library():
    for node in ast.walk(ast.parse(inspect.getsource(fp8))):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            assert name.split(".")[0] not in {"ml_dtypes", "torch", "jax"}, f"import {name} is not allowed"


def weights(outlier: float = 1.0) -> np.ndarray:
    w = np.random.default_rng(0).standard_normal((64, 256)) * 0.02
    w[3] *= outlier
    return w


def test_per_tensor_scale_maps_amax_to_448():
    w = weights()
    before = w.copy()
    q, scale = quantize_per_tensor(w)
    assert scale == pytest.approx(np.abs(w).max() / E4M3_MAX)
    assert np.abs(q).max() == 448
    np.testing.assert_array_equal(round_to_e4m3(q), q)
    assert relative_error(w, q * scale) < 0.03
    np.testing.assert_array_equal(w, before)
    q, scale = quantize_per_tensor(np.zeros((2, 3)))
    assert scale == 1.0 and not q.any()


def test_per_channel_scales_each_row():
    w = weights()
    w[5] = 0.0
    q, scales = quantize_per_channel(w)
    assert scales.shape == (64, 1)
    assert scales[5, 0] == 1.0
    np.testing.assert_allclose(scales[:, 0][np.arange(64) != 5], np.abs(np.delete(w, 5, axis=0)).max(axis=1) / 448)
    np.testing.assert_array_equal(np.abs(q).max(axis=1)[np.arange(64) != 5], 448)
    assert relative_error(w, q * scales) < 0.03


def test_per_channel_helps_only_when_the_outlier_pushes_rows_into_subnormals():
    w = weights(outlier=1e4)
    rows = np.arange(64) != 3
    q, scale = quantize_per_tensor(w)
    tensor_err = relative_error(w[rows], (q * scale)[rows])
    q, scales = quantize_per_channel(w)
    channel_err = relative_error(w[rows], (q * scales)[rows])
    assert channel_err < 0.03 < tensor_err
