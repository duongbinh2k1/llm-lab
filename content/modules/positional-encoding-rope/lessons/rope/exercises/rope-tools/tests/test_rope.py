import ast
import math
from pathlib import Path

import numpy as np
import pytest
from rope import (
    apply_rope,
    apply_rope_half,
    apply_rope_interleaved,
    half_to_interleaved,
    interleaved_to_half,
    linear_scaled_inv_freq,
    llama3_inv_freq,
    ntk_aware_base,
    rope_angles,
    rope_inv_freq,
    rope_score,
    rope_score_by_offset,
    yarn_attention_factor,
)

# Reference values computed once with the `_compute_llama3_parameters` formula of Hugging Face transformers (float32,
# torch 2.16): head_dim 128, rope_theta 500000, factor 8, low_freq_factor 1, high_freq_factor 4, original 8192.
L3_IDX = [0, 10, 28, 29, 30, 31, 32, 33, 34, 35, 50, 63]
L3_BASE = [1.0, 0.1286873817, 0.003211446106, 0.002616099082, 0.002131119603, 0.001736046746, 0.001414213446,
           0.001152042649, 0.0009384738514, 0.0007644969737, 3.529227615e-05, 2.455140702e-06]  # fmt: skip
L3_SCALED = [1.0, 0.1286873817, 0.003211446106, 0.00216657063, 0.001371893683, 0.0008567514597, 0.000524846022,
             0.0003126936499, 0.0001785077911, 9.556212171e-05, 4.411534519e-06, 3.068925878e-07]  # fmt: skip
# Same formula with head_dim 64, theta 10000, factor 4, low 1, high 2, original 2048.
L3_ALT = [1.0, 0.7498942018, 0.5623413324, 0.4216965139, 0.3162277639, 0.2371373624, 0.1778279394, 0.1333521456,
          0.1000000015, 0.07498941571, 0.05623412877, 0.04216964915, 0.03162277862, 0.02371373586, 0.01778279431,
          0.01333521493, 0.009999999776, 0.007498942316, 0.004918860272, 0.002238734625, 0.0008634811966,
          0.0005928434548, 0.0004445698578, 0.0003333803616, 0.0002500000119, 0.0001874735462, 0.0001405853254,
          0.000105424122, 7.905694656e-05, 5.928434621e-05, 4.445698505e-05, 3.333803761e-05]  # fmt: skip


def complex_rope(x, positions, inv_freq):
    """Independent interleaved RoPE: view pairs as complex numbers and multiply by exp(i * angle)."""
    z = x[..., 0::2] + 1j * x[..., 1::2]
    z = z * np.exp(1j * np.outer(positions, inv_freq))
    out = np.empty(x.shape)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


def matrix_rope_half(x, positions, inv_freq):
    """Independent half-layout RoPE: an explicit rotation matrix per position, acting on pairs (i, i + d/2)."""
    d = x.shape[-1]
    out = np.empty(x.shape)
    for t, p in enumerate(positions):
        r = np.zeros((d, d))
        for i, f in enumerate(inv_freq):
            c, s = math.cos(p * f), math.sin(p * f)
            r[i, i], r[i, i + d // 2], r[i + d // 2, i], r[i + d // 2, i + d // 2] = c, -s, s, c
        out[..., t, :] = x[..., t, :] @ r.T
    return out


def hf_permute_rows(n_rows, n_heads):
    """Row index order produced by the HF permute, built from index arithmetic."""
    hd = n_rows // n_heads
    order = []
    for h in range(n_heads):
        order += [h * hd + 2 * j for j in range(hd // 2)] + [h * hd + 2 * j + 1 for j in range(hd // 2)]
    return order


def rng(*seed):
    return np.random.default_rng(list(seed))


class TestFrequencies:
    def test_inv_freq_values(self):
        np.testing.assert_allclose(rope_inv_freq(8), [1.0, 0.1, 0.01, 0.001], rtol=1e-14)
        f = rope_inv_freq(128, 500000.0)
        assert f.shape == (64,) and f.dtype == np.float64
        np.testing.assert_allclose(f[L3_IDX], L3_BASE, rtol=2e-7)

    @pytest.mark.parametrize("head_dim, base", [(7, 1e4), (0, 1e4), (8, 1.0), (8, 0.5)])
    def test_inv_freq_errors(self, head_dim, base):
        with pytest.raises(ValueError):
            rope_inv_freq(head_dim, base)

    def test_angles(self):
        a = rope_angles([0, 1, 5], [1.0, 0.25])
        np.testing.assert_allclose(a, [[0, 0], [1, 0.25], [5, 1.25]], atol=0)
        with pytest.raises(ValueError):
            rope_angles([[1, 2]], [1.0])
        with pytest.raises(ValueError):
            rope_angles([1, 2], [1.0, -0.5])
        with pytest.raises(ValueError):
            rope_angles([], [1.0])


class TestApply:
    def test_interleaved_matches_complex(self):
        x = rng(0).standard_normal((3, 7, 16))
        pos = np.arange(7) + 3.0
        f = rope_inv_freq(16)
        np.testing.assert_allclose(apply_rope_interleaved(x, pos, f), complex_rope(x, pos, f), atol=1e-13)

    def test_half_matches_matrix(self):
        x = rng(1).standard_normal((2, 5, 8))
        pos = np.array([0.0, 1.0, 2.0, 100.0, 4096.0])
        f = rope_inv_freq(8)
        np.testing.assert_allclose(apply_rope_half(x, pos, f), matrix_rope_half(x, pos, f), atol=1e-12)

    def test_hand_example(self):
        x = np.array([[1.0, 0.0, 0.0, 1.0]])
        out_i = apply_rope_interleaved(x, [1.0], [math.pi / 2, math.pi])
        np.testing.assert_allclose(out_i, [[0.0, 1.0, 0.0, -1.0]], atol=1e-15)
        out_h = apply_rope_half(x, [1.0], [math.pi / 2, math.pi])
        np.testing.assert_allclose(out_h, [[0.0, 0.0, 1.0, -1.0]], atol=1e-15)

    @pytest.mark.parametrize("fn", [apply_rope_interleaved, apply_rope_half])
    def test_position_zero_and_norm(self, fn):
        x = rng(2).standard_normal((4, 32))
        f = rope_inv_freq(32)
        np.testing.assert_allclose(fn(x, np.zeros(4), f), x, atol=0)
        out = fn(x, np.arange(4) * 1000.0, f)
        np.testing.assert_allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-13)

    def test_layouts_are_permutations_of_each_other(self):
        x = rng(3).standard_normal((6, 16))
        pos = np.arange(6.0)
        f = rope_inv_freq(16)
        order = np.r_[0:16:2, 1:16:2]  # interleaved pairs (2i, 2i+1) -> half pairs (i, i + 8)
        np.testing.assert_allclose(apply_rope_half(x[:, order], pos, f), apply_rope_interleaved(x, pos, f)[:, order])

    def test_dispatch(self):
        x = rng(4).standard_normal((2, 4))
        f = rope_inv_freq(4)
        np.testing.assert_array_equal(apply_rope(x, [0.0, 3.0], f, "interleaved"), apply_rope_interleaved(x, [0, 3], f))
        np.testing.assert_array_equal(apply_rope(x, [0.0, 3.0], f), apply_rope_half(x, [0, 3], f))
        with pytest.raises(ValueError):
            apply_rope(x, [0.0, 3.0], f, "complex")

    @pytest.mark.parametrize("fn", [apply_rope_interleaved, apply_rope_half])
    def test_shape_errors(self, fn):
        f = rope_inv_freq(8)
        with pytest.raises(ValueError):
            fn(np.zeros((3, 8)), [0, 1], f)
        with pytest.raises(ValueError):
            fn(np.zeros((2, 6)), [0, 1], f)
        with pytest.raises(ValueError):
            fn(np.zeros(8), [0], f)
        with pytest.raises(ValueError):
            fn(np.full((2, 8), np.inf), [0, 1], f)


class TestRelative:
    @pytest.mark.parametrize("layout", ["interleaved", "half"])
    def test_score_depends_on_offset_only(self, layout):
        q, k = rng(5).standard_normal((2, 64))
        f = rope_inv_freq(64)
        ref = rope_score(q, k, 5, 2, f, layout)
        for m in (105, 10005, 77777):
            assert math.isclose(rope_score(q, k, m, m - 3, f, layout), ref, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(rope_score_by_offset(q, k, -3, f, layout), ref, rel_tol=1e-11, abs_tol=1e-11)

    def test_score_value(self):
        q, k = rng(6).standard_normal((2, 8))
        f = rope_inv_freq(8)
        expected = complex_rope(q[None], [7.0], f)[0] @ complex_rope(k[None], [3.0], f)[0]
        assert math.isclose(rope_score(q, k, 7, 3, f, "interleaved"), expected, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rope_score(q, k, 0, 0, f), float(q @ k), rel_tol=1e-14)

    def test_offset_zero_is_plain_dot(self):
        q, k = rng(7).standard_normal((2, 16))
        assert math.isclose(rope_score_by_offset(q, k, 0, rope_inv_freq(16)), float(q @ k), rel_tol=1e-14)

    def test_long_term_decay_of_same_content(self):
        qs = rng(8).standard_normal((400, 64))
        f = rope_inv_freq(64)
        means = [np.mean([rope_score_by_offset(q, q, r, f) for q in qs]) / 64 for r in (0, 4, 64, 1024)]
        assert means[0] > means[1] > means[2] > means[3]


class TestConversion:
    def test_matches_hf_permute_order(self):
        w = rng(9).standard_normal((32, 5))
        np.testing.assert_array_equal(interleaved_to_half(w, 4), w[hf_permute_rows(32, 4)])
        idx = interleaved_to_half(np.arange(8.0)[:, None], 1).ravel()
        np.testing.assert_array_equal(idx, [0, 2, 4, 6, 1, 3, 5, 7])

    def test_inverse(self):
        w = rng(10).standard_normal((48, 7))
        np.testing.assert_array_equal(interleaved_to_half(half_to_interleaved(w, 3), 3), w)
        np.testing.assert_array_equal(half_to_interleaved(interleaved_to_half(w, 3), 3), w)

    def test_scores_match_after_conversion(self):
        n_heads, dim, n = 4, 64, 9
        x = rng(11).standard_normal((n, dim))
        w_q, w_k = rng(12).standard_normal((2, dim, dim))
        pos = np.arange(n, dtype=float) + 40
        f = rope_inv_freq(dim // n_heads)

        def scores(wq, wk, layout):
            q = (x @ wq.T).reshape(n, n_heads, -1).transpose(1, 0, 2)
            k = (x @ wk.T).reshape(n, n_heads, -1).transpose(1, 0, 2)
            q, k = apply_rope(q, pos, f, layout), apply_rope(k, pos, f, layout)
            return q @ k.transpose(0, 2, 1)

        meta = scores(w_q, w_k, "interleaved")
        hf = scores(interleaved_to_half(w_q, n_heads), interleaved_to_half(w_k, n_heads), "half")
        np.testing.assert_allclose(hf, meta, atol=1e-10)
        wrong = scores(w_q, w_k, "half")
        assert np.abs(wrong - meta).max() > 1.0

    @pytest.mark.parametrize("args", [(np.zeros((10, 4)), 3), (np.zeros((8, 4)), 0), (np.zeros(8), 1)])
    def test_errors(self, args):
        with pytest.raises(ValueError):
            interleaved_to_half(*args)
        with pytest.raises(ValueError):
            half_to_interleaved(*args)


class TestExtension:
    def test_linear_is_position_interpolation(self):
        f = rope_inv_freq(16)
        np.testing.assert_allclose(linear_scaled_inv_freq(f, 4.0), f / 4.0, rtol=1e-15)
        x = rng(13).standard_normal((3, 16))
        pos = np.array([0.0, 4096.0, 8000.0])
        a = apply_rope_half(x, pos, linear_scaled_inv_freq(f, 4.0))
        np.testing.assert_allclose(a, apply_rope_half(x, pos / 4.0, f), atol=1e-12)
        with pytest.raises(ValueError):
            linear_scaled_inv_freq(f, 0.5)

    @pytest.mark.parametrize("bad", [[1.0, -0.5], [[1.0, 0.5]], [], [1.0, np.nan]])
    def test_linear_validates_inv_freq(self, bad):
        with pytest.raises(ValueError):
            linear_scaled_inv_freq(bad, 2.0)

    def test_ntk_base(self):
        assert math.isclose(ntk_aware_base(10000.0, 4.0, 128), 40889.94243248622, rel_tol=1e-12)
        b = ntk_aware_base(10000.0, 8.0, 64)
        f, g = rope_inv_freq(64), rope_inv_freq(64, b)
        assert f[0] == g[0] and math.isclose(f[-1] / g[-1], 8.0, rel_tol=1e-12)
        for args in [(1.0, 2.0, 64), (0.5, 2.0, 64), (1e4, 0.5, 64), (1e4, 2.0, 2), (1e4, 2.0, 63)]:
            with pytest.raises(ValueError):
                ntk_aware_base(*args)

    def test_yarn_factor(self):
        assert math.isclose(yarn_attention_factor(8.0), 1.2079441541679836, rel_tol=1e-14)
        assert yarn_attention_factor(1.0) == 1.0 and yarn_attention_factor(0.5) == 1.0
        assert math.isclose(yarn_attention_factor(32.0) ** 2, 1.8132604340394958, rel_tol=1e-13)
        for bad in (0.0, -2.0):
            with pytest.raises(ValueError):
                yarn_attention_factor(bad)

    def test_llama3_reference(self):
        got = llama3_inv_freq(rope_inv_freq(128, 500000.0))
        assert got.shape == (64,) and got.dtype == np.float64
        np.testing.assert_allclose(got[L3_IDX], L3_SCALED, rtol=1e-6)

    def test_llama3_alt_parameters(self):
        got = llama3_inv_freq(rope_inv_freq(64), 4.0, 1.0, 2.0, 2048)
        np.testing.assert_allclose(got, L3_ALT, rtol=1e-6)

    def test_llama3_bands(self):
        f = rope_inv_freq(128, 500000.0)
        ratio = f / llama3_inv_freq(f)
        np.testing.assert_allclose(ratio[:29], 1.0, rtol=1e-15)
        np.testing.assert_allclose(ratio[35:], 8.0, rtol=1e-13)
        assert np.all(np.diff(ratio[28:36]) > 0)

    def test_llama3_band_edges_inclusive(self):
        length = 8192
        f = np.array([2 * math.pi / (length / 4), 2 * math.pi / length])  # wavelengths exactly 2048 and 8192
        np.testing.assert_allclose(llama3_inv_freq(f), [f[0], f[1] / 8.0], rtol=1e-14)

    @pytest.mark.parametrize("kwargs", [{"factor": 0.5}, {"low_freq_factor": 0.0}, {"high_freq_factor": 1.0},
                                        {"original_max_position_embeddings": 0}])  # fmt: skip
    def test_llama3_errors(self, kwargs):
        with pytest.raises(ValueError):
            llama3_inv_freq(rope_inv_freq(16), **kwargs)


def test_inputs_not_mutated():
    x = rng(14).standard_normal((2, 3, 8))
    x_copy = x.copy()
    pos = np.array([1.0, 2.0, 3.0])
    f = rope_inv_freq(8)
    f_copy = f.copy()
    w = rng(15).standard_normal((8, 3))
    w_copy = w.copy()
    apply_rope_interleaved(x, pos, f)
    apply_rope_half(x, pos, f)
    interleaved_to_half(w, 2)
    half_to_interleaved(w, 2)
    llama3_inv_freq(f)
    linear_scaled_inv_freq(f, 2.0)
    np.testing.assert_array_equal(x, x_copy)
    np.testing.assert_array_equal(pos, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(f, f_copy)
    np.testing.assert_array_equal(w, w_copy)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "rope.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "math", "numpy", "typing"}, f"do not import {sorted(modules)}"
