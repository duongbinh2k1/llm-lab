import ast
from pathlib import Path

import numpy as np
import pytest
from conv import (
    Conv2dCache,
    Conv2dGrads,
    ConvSpec,
    ReceptiveField,
    col2im,
    conv2d_backward,
    conv2d_forward,
    conv_output_size,
    im2col,
    max_pool2d_backward,
    max_pool2d_forward,
    receptive_fields,
)

# Reference values computed with torch.nn.functional.conv2d / max_pool2d (float64) and autograd.
# Inputs are dyadic rationals, so every value below is exact.
A_Y = np.array(
    [
        [-0.75, -0.625, -1.75],
        [-0.875, -1.125, 5.0],
        [0.75, -1.125, 0.0],
        [-4.375, 0.875, -1.375],
        [4.0, 2.5, -2.25],
        [-2.0, -4.25, 0.0],
        [-0.875, -1.0, 3.5],
        [-0.625, -1.625, 0.25],
        [-0.25, -1.125, 0.125],
    ]
).reshape(1, 3, 3, 3)
A_DX = np.array(
    [
        [-1.0, 0.0, -0.25, -1.5, -0.75],
        [3.25, 0.5, -1.75, 3.75, -0.5],
        [1.25, -2.0, 0.75, 2.75, -1.0],
        [-1.75, 1.5, 0.75, -1.5, 3.25],
        [-0.25, -1.5, -0.75, 0.75, 1.25],
        [-1.0, 2.75, 0.75, -2.0, 1.25],
        [-0.5, 3.75, -1.75, 0.5, 3.25],
        [-0.75, -1.5, -0.25, 0.0, -1.0],
        [0.75, 1.5, -1.75, -4.25, -0.5],
        [0.75, -2.0, 1.25, 0.75, -0.75],
    ]
).reshape(1, 2, 5, 5)
A_DW = np.array(
    [
        [1.375, -2.875, 0.625],
        [0.75, -0.125, -1.5],
        [1.0, 1.625, -2.25],
        [1.5, -3.125, 0.375],
        [0.875, -4.25, 1.125],
        [1.25, 1.875, -2.375],
        [0.625, 1.125, -0.75],
        [-1.5, 0.125, -0.625],
        [-2.25, 1.25, 1.375],
        [0.375, 1.25, -0.75],
        [1.125, 1.75, -1.75],
        [-2.375, 1.25, 1.5],
        [-0.75, -1.125, 1.0],
        [-0.625, 0.375, -0.375],
        [1.375, -2.875, 0.625],
        [-0.75, -1.25, 1.25],
        [-1.75, 0.25, 1.0],
        [1.5, -3.125, 0.375],
    ]
).reshape(3, 2, 3, 3)
A_DB = np.array([0.0, -1.0, 0.5])
B_Y = np.array(
    [
        [-1.625, 2.375, -2.25, 1.875, 1.375, -4.0],
        [1.75, 1.625, -5.0, 1.875, 2.125, -3.25],
        [1.125, -2.75, 3.25, 2.375, -3.0, -1.0],
        [2.625, -4.0, -0.625, 2.625, -2.0, 0.0],
        [-0.125, 1.0, 1.875, -1.375, -1.375, 1.375],
        [-1.625, -0.5, 1.625, -1.625, -1.375, 1.375],
        [0.125, -2.375, 0.5, -0.75, 0.875, 1.25],
        [0.25, -0.875, 2.625, 0.0, 0.375, 0.75],
        [-1.875, 2.0, 0.125, -3.0, 1.0, -0.375],
        [-3.375, 3.25, 0.625, -2.5, 1.0, -0.375],
        [1.25, 1.375, -4.25, 2.25, 0.375, -1.375],
        [2.0, 2.125, -3.75, 2.75, 0.875, -0.875],
    ]
).reshape(1, 2, 6, 6)
B_DX = np.array(
    [
        [-2.25, 2.5, -1.25, 3.0, -1.75, -2.0],
        [2.5, -1.5, 3.0, -4.0, -2.0, 2.75],
        [1.25, 0.75, -5.75, -0.5, 1.25, 2.5],
        [0.75, -1.0, -0.5, 1.0, 2.5, 1.25],
        [-0.5, -1.25, -0.75, 0.75, 2.75, -2.0],
        [-1.25, -0.75, 0.75, 3.5, -2.0, -1.75],
    ]
).reshape(1, 1, 6, 6)
B_DW = np.array(
    [
        [-0.125, 0.25, 0.0],
        [4.0, 2.25, 0.125],
        [-2.375, 1.25, -2.375],
        [0.625, -1.5, -1.875],
        [0.0, -3.375, 3.625],
        [0.0, 0.0, -0.375],
    ]
).reshape(2, 1, 3, 3)
P_Y = np.array(
    [
        [1.006, 1.264],
        [1.017, 1.264],
        [1.286, 1.039],
        [1.297, 1.297],
    ]
).reshape(1, 2, 2, 2)
P_DX = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.5],
        [0.0, 0.0, -0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
).reshape(1, 2, 5, 5)


def pattern(shape, mul, mod, off, div):
    n = int(np.prod(shape))
    return ((np.arange(n) * mul) % mod - off).reshape(shape) / div


def naive_conv(x, w, b, stride, padding, dilation):
    """Direct definition: y[n, o, p, q] = b[o] + sum_{c,i,j} w[o, c, i, j] * xpad[n, c, p*s + i*d, q*s + j*d]."""
    n, _, h, wd = x.shape
    co, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    ho = (h + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    wo = (wd + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    y = np.zeros((n, co, ho, wo))
    for p in range(ho):
        for q in range(wo):
            for i in range(kh):
                for j in range(kw):
                    patch = xp[:, :, p * stride + i * dilation, q * stride + j * dilation]  # (n, c)
                    y[:, :, p, q] += patch @ w[:, :, i, j].T
    return y + (0 if b is None else b[None, :, None, None])


def case_a():
    x = pattern((1, 2, 5, 5), 7, 11, 5, 4)
    w = pattern((3, 2, 3, 3), 5, 7, 3, 2)
    return x, w, np.array([0.5, -1.0, 0.25]), pattern((1, 3, 3, 3), 3, 5, 2, 2)


def case_b():
    return pattern((1, 1, 6, 6), 7, 11, 5, 4), pattern((2, 1, 3, 3), 5, 7, 3, 2), pattern((1, 2, 6, 6), 3, 5, 2, 2)


def random_case(seed, n=2, c=3, h=7, w=6, co=4, k=3):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, c, h, w)), rng.standard_normal((co, c, k, k)), rng.standard_normal(co)


class TestOutputSize:
    @pytest.mark.parametrize(
        ("args", "expected"),
        [
            ((224, 7, 2, 3, 1), 112),
            ((56, 3, 1, 1, 1), 56),
            ((56, 1, 2, 0, 1), 28),
            ((5, 3, 2, 1, 1), 3),
            ((10, 3, 2, 2, 2), 5),
            ((224, 14, 14, 0, 1), 16),
            ((7, 2, 3, 0, 1), 2),
            ((3, 3, 1, 0, 1), 1),
        ],
    )
    def test_formula(self, args, expected):
        assert conv_output_size(*args) == expected

    def test_defaults(self):
        assert conv_output_size(32, 5) == 28

    @pytest.mark.parametrize(
        "args", [(0, 3, 1, 0, 1), (5, 0, 1, 0, 1), (5, 3, 0, 0, 1), (5, 3, 1, -1, 1), (5, 3, 1, 0, 0), (4, 3, 1, 0, 2)]
    )
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            conv_output_size(*args)


class TestReceptiveField:
    def test_three_3x3_layers_see_7x7(self):
        assert receptive_fields([ConvSpec(3)] * 3) == (
            ReceptiveField(3, 1),
            ReceptiveField(5, 1),
            ReceptiveField(7, 1),
        )

    def test_stride_multiplies_later_growth(self):
        rf = receptive_fields([ConvSpec(7, 2), ConvSpec(3, 2), ConvSpec(3), ConvSpec(3, 2), ConvSpec(3)])
        assert [(r.size, r.jump) for r in rf] == [(7, 2), (11, 4), (19, 4), (27, 8), (43, 8)]

    def test_dilation_grows_exponentially(self):
        rf = receptive_fields([ConvSpec(3, 1, 1), ConvSpec(3, 1, 2), ConvSpec(3, 1, 4), ConvSpec(3, 1, 8)])
        assert [r.size for r in rf] == [3, 7, 15, 31]

    def test_vgg16_pool5(self):
        s = ConvSpec
        block = [s(3), s(3), s(2, 2)]
        layers = block + block + [s(3)] * 3 + [s(2, 2)] + ([s(3)] * 3 + [s(2, 2)]) * 2
        assert receptive_fields(layers)[-1] == ReceptiveField(212, 32)

    def test_invalid(self):
        with pytest.raises(ValueError):
            receptive_fields([])
        with pytest.raises(ValueError):
            receptive_fields([ConvSpec(3), ConvSpec(0)])
        with pytest.raises(ValueError):
            receptive_fields([ConvSpec(3, 0)])
        with pytest.raises(ValueError):
            receptive_fields([ConvSpec(3, 1, 0)])


class TestIm2col:
    def test_exact_layout_small(self):
        x = np.arange(2 * 3 * 3, dtype=float).reshape(1, 2, 3, 3)
        cols = im2col(x, 2, 2)
        assert cols.shape == (1, 8, 4)
        # row c*4 + i*2 + j, column oh*2 + ow
        assert cols[0, 0].tolist() == [0, 1, 3, 4]
        assert cols[0, 3].tolist() == [4, 5, 7, 8]
        assert cols[0, 4].tolist() == [9, 10, 12, 13]
        assert cols[0, :, 3].tolist() == [4, 5, 7, 8, 13, 14, 16, 17]

    def test_padding_reads_zeros(self):
        cols = im2col(np.ones((1, 1, 2, 2)), 3, 3, padding=1)
        assert cols.shape == (1, 9, 4)
        assert cols[0, :, 0].tolist() == [0, 0, 0, 0, 1, 1, 0, 1, 1]

    @pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 0, 1), (2, 1, 1), (1, 2, 2), (3, 1, 2)])
    def test_matches_direct_indexing(self, stride, padding, dilation):
        x = np.random.default_rng([1, stride, padding, dilation]).standard_normal((2, 2, 9, 8))
        cols = im2col(x, 3, 2, stride, padding, dilation)
        xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
        ho = conv_output_size(9, 3, stride, padding, dilation)
        wo = conv_output_size(8, 2, stride, padding, dilation)
        assert cols.shape == (2, 2 * 3 * 2, ho * wo)
        for c in range(2):
            for i in range(3):
                for j in range(2):
                    for oh in range(ho):
                        for ow in range(wo):
                            expected = xp[:, c, oh * stride + i * dilation, ow * stride + j * dilation]
                            assert np.array_equal(cols[:, c * 6 + i * 2 + j, oh * wo + ow], expected)

    def test_result_is_writable_copy_and_input_untouched(self):
        x = np.arange(16.0).reshape(1, 1, 4, 4)
        before = x.copy()
        cols = im2col(x, 3, 3)
        cols[...] = -1
        assert np.array_equal(x, before)

    def test_rejects_non_4d(self):
        with pytest.raises(ValueError):
            im2col(np.zeros((3, 4, 4)), 2, 2)
        with pytest.raises(ValueError):
            im2col(np.zeros((1, 1, 2, 2)), 3, 3)


class TestCol2im:
    def test_counts_how_many_windows_read_each_pixel(self):
        counts = col2im(np.ones((1, 4, 4)), (1, 1, 3, 3), 2, 2)
        assert counts[0, 0].tolist() == [[1, 2, 1], [2, 4, 2], [1, 2, 1]]

    def test_padding_and_stride_coverage(self):
        counts = col2im(np.ones((1, 9, 4)), (1, 1, 4, 4), 3, 3, stride=2, padding=1)
        assert counts[0, 0].tolist() == [[1, 2, 1, 1], [2, 4, 2, 2], [1, 2, 1, 1], [1, 2, 1, 1]]

    @pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 0, 1), (2, 1, 1), (1, 2, 2), (3, 0, 1)])
    def test_is_adjoint_of_im2col(self, stride, padding, dilation):
        rng = np.random.default_rng([2, stride, padding, dilation])
        x = rng.standard_normal((2, 3, 10, 9))
        cols = im2col(x, 3, 3, stride, padding, dilation)
        c = rng.standard_normal(cols.shape)
        back = col2im(c, x.shape, 3, 3, stride, padding, dilation)
        assert back.shape == x.shape
        assert np.isclose(np.sum(cols * c), np.sum(x * back), rtol=1e-12)

    def test_is_adjoint_of_im2col_non_square_kernel(self):
        rng = np.random.default_rng(33)
        x = rng.standard_normal((1, 2, 9, 7))
        cols = im2col(x, 3, 2, 2, 1, 2)
        c = rng.standard_normal(cols.shape)
        assert np.isclose(np.sum(cols * c), np.sum(x * col2im(c, x.shape, 3, 2, 2, 1, 2)), rtol=1e-12)

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            col2im(np.ones((1, 4, 5)), (1, 1, 3, 3), 2, 2)


class TestForward:
    def test_matches_torch_stride_2_padding_1(self):
        x, w, b, _ = case_a()
        y, cache = conv2d_forward(x, w, b, stride=2, padding=1)
        assert isinstance(cache, Conv2dCache)
        np.testing.assert_allclose(y, A_Y, rtol=0, atol=1e-12)

    def test_matches_torch_dilation_2_no_bias(self):
        x, w, _ = case_b()
        y, _ = conv2d_forward(x, w, None, stride=1, padding=2, dilation=2)
        np.testing.assert_allclose(y, B_Y, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 1, 1), (2, 0, 1), (1, 0, 2), (2, 2, 2)])
    def test_matches_direct_definition(self, stride, padding, dilation):
        x, w, b = random_case([3, stride, padding, dilation])
        y, _ = conv2d_forward(x, w, b, stride, padding, dilation)
        np.testing.assert_allclose(y, naive_conv(x, w, b, stride, padding, dilation), rtol=1e-12, atol=1e-12)

    def test_cache_holds_im2col_and_settings(self):
        x, w, b = random_case(4)
        _, cache = conv2d_forward(x, w, b, stride=2, padding=1)
        assert cache.x_shape == x.shape and cache.stride == 2 and cache.padding == 1 and cache.dilation == 1
        np.testing.assert_array_equal(cache.cols, im2col(x, 3, 3, 2, 1))
        np.testing.assert_array_equal(cache.weight, w)

    def test_translation_equivariance_stride_1(self):
        x, w, _ = random_case(5, n=1, c=2, h=10, w=10, co=3)
        shifted = np.zeros_like(x)
        shifted[:, :, 2:, 1:] = x[:, :, :-2, :-1]
        y, _ = conv2d_forward(x, w, padding=1)
        ys, _ = conv2d_forward(shifted, w, padding=1)
        np.testing.assert_allclose(ys[:, :, 3:-1, 2:-1], y[:, :, 1:-3, 1:-2], atol=1e-12)

    def test_linear_in_input(self):
        x, w, _ = random_case(6)
        x2 = np.random.default_rng(7).standard_normal(x.shape)
        y1, _ = conv2d_forward(x, w)
        y2, _ = conv2d_forward(x2, w)
        y3, _ = conv2d_forward(2 * x - 3 * x2, w)
        np.testing.assert_allclose(y3, 2 * y1 - 3 * y2, atol=1e-11)

    def test_inputs_not_mutated(self):
        x, w, b = random_case(8)
        copies = (x.copy(), w.copy(), b.copy())
        y, cache = conv2d_forward(x, w, b, padding=1)
        conv2d_backward(np.ones_like(y), cache)
        for orig, copy in zip((x, w, b), copies, strict=True):
            np.testing.assert_array_equal(orig, copy)

    def test_rejects_bad_shapes(self):
        x, w, b = random_case(9)
        with pytest.raises(ValueError):
            conv2d_forward(x[:, :2], w, b)
        with pytest.raises(ValueError):
            conv2d_forward(x, w, b[:2])
        with pytest.raises(ValueError):
            conv2d_forward(x[0], w, b)
        with pytest.raises(ValueError):
            conv2d_forward(x, w[0], b)
        with pytest.raises(ValueError):
            conv2d_forward(x, np.full_like(w, np.nan), b)


class TestBackward:
    def test_matches_torch_stride_2_padding_1(self):
        x, w, b, g = case_a()
        _, cache = conv2d_forward(x, w, b, stride=2, padding=1)
        grads = conv2d_backward(g, cache)
        assert isinstance(grads, Conv2dGrads)
        np.testing.assert_allclose(grads.dx, A_DX, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grads.dweight, A_DW, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grads.dbias, A_DB, rtol=0, atol=1e-12)

    def test_matches_torch_dilation_2(self):
        x, w, g = case_b()
        _, cache = conv2d_forward(x, w, None, padding=2, dilation=2)
        grads = conv2d_backward(g, cache)
        np.testing.assert_allclose(grads.dx, B_DX, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grads.dweight, B_DW, rtol=0, atol=1e-12)

    @pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 1, 1), (2, 1, 1), (1, 2, 2)])
    def test_central_differences(self, stride, padding, dilation):
        rng = np.random.default_rng([10, stride, padding, dilation])
        x, w, b = random_case([11, stride], n=1, c=2, h=6, w=5, co=2)
        y, cache = conv2d_forward(x, w, b, stride, padding, dilation)
        g = rng.standard_normal(y.shape)
        grads = conv2d_backward(g, cache)

        def loss(xx, ww, bb):
            return float(np.sum(g * conv2d_forward(xx, ww, bb, stride, padding, dilation)[0]))

        eps = 1e-6
        for arr, grad, pos in ((x, grads.dx, 0), (w, grads.dweight, 1), (b, grads.dbias, 2)):
            num = np.zeros_like(arr)
            for idx in np.ndindex(arr.shape):
                plus, minus = [x, w, b], [x, w, b]
                ap, am = arr.copy(), arr.copy()
                ap[idx] += eps
                am[idx] -= eps
                plus[pos], minus[pos] = ap, am
                num[idx] = (loss(*plus) - loss(*minus)) / (2 * eps)
            np.testing.assert_allclose(grad, num, rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize(("stride", "padding", "dilation"), [(1, 1, 1), (2, 1, 2)])
    def test_non_square_kernel_forward_and_backward(self, stride, padding, dilation):
        x, _, b = random_case([30, stride], n=2, c=2, h=7, w=8, co=3)
        w = np.random.default_rng([31, stride]).standard_normal((3, 2, 3, 2))
        y, cache = conv2d_forward(x, w, b, stride, padding, dilation)
        np.testing.assert_allclose(y, naive_conv(x, w, b, stride, padding, dilation), rtol=1e-12, atol=1e-12)
        g = np.random.default_rng([32, stride]).standard_normal(y.shape)
        grads = conv2d_backward(g, cache)
        linear = np.sum(g * (y - b[None, :, None, None]))  # y - b is linear in x and in w separately
        assert np.isclose(np.sum(grads.dx * x), linear, rtol=1e-10)
        assert np.isclose(np.sum(grads.dweight * w), linear, rtol=1e-10)

    def test_dx_is_transposed_convolution(self):
        """Stride 1, no padding: dx is the full convolution of grad_y with the flipped kernel."""
        x, w, _ = random_case(12, n=1, c=2, h=6, w=7, co=3)
        y, cache = conv2d_forward(x, w)
        g = np.random.default_rng(13).standard_normal(y.shape)
        grads = conv2d_backward(g, cache)
        flipped = w[:, :, ::-1, ::-1].transpose(1, 0, 2, 3)  # (C_in, C_out, kh, kw)
        expected = naive_conv(g, flipped, None, stride=1, padding=2, dilation=1)
        np.testing.assert_allclose(grads.dx, expected, atol=1e-12)

    def test_stride_leaves_unread_pixels_with_zero_gradient(self):
        x, w, _ = random_case(14, n=1, c=1, h=6, w=6, co=1)
        y, cache = conv2d_forward(x, w, stride=2)
        assert y.shape == (1, 1, 2, 2)
        grads = conv2d_backward(np.ones_like(y), cache)
        assert np.all(grads.dx[..., 5, :] == 0) and np.all(grads.dx[..., :, 5] == 0)
        assert np.any(grads.dx[..., 4, :] != 0)

    def test_dweight_sums_over_batch(self):
        x, w, b = random_case(20, n=3, c=2, h=7, w=6, co=3)
        y, cache = conv2d_forward(x, w, b, stride=2, padding=1)
        g = np.random.default_rng(21).standard_normal(y.shape)
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        expected = np.zeros_like(w)
        for i in range(3):
            for j in range(3):
                patch = xp[:, :, i : i + 2 * y.shape[2] : 2, j : j + 2 * y.shape[3] : 2]  # (n, c, ho, wo)
                expected[:, :, i, j] = np.einsum("nopq,ncpq->oc", g, patch)
        np.testing.assert_allclose(conv2d_backward(g, cache).dweight, expected, atol=1e-12)

    def test_dbias_sums_over_batch_and_positions(self):
        x, w, b = random_case(15)
        y, cache = conv2d_forward(x, w, b, padding=1)
        g = np.random.default_rng(16).standard_normal(y.shape)
        np.testing.assert_allclose(conv2d_backward(g, cache).dbias, g.sum(axis=(0, 2, 3)), atol=1e-12)

    def test_rejects_wrong_grad_shape(self):
        x, w, b = random_case(17)
        y, cache = conv2d_forward(x, w, b)
        with pytest.raises(ValueError):
            conv2d_backward(np.ones(y.shape[:-1] + (y.shape[-1] + 1,)), cache)
        with pytest.raises(ValueError):
            conv2d_backward(np.full(y.shape, np.inf), cache)

    def test_rejects_grad_with_transposed_spatial_dims(self):
        y, cache = conv2d_forward(np.ones((1, 1, 5, 4)), np.ones((1, 1, 3, 1)))
        assert y.shape == (1, 1, 3, 4)
        with pytest.raises(ValueError):
            conv2d_backward(np.ones((1, 1, 4, 3)), cache)


class TestMaxPool:
    def test_matches_torch_overlapping_windows(self):
        x = pattern((1, 2, 5, 5), 7, 11, 5, 4) + np.arange(50).reshape(1, 2, 5, 5) * 1e-3
        y, cache = max_pool2d_forward(x, 3, 2)
        np.testing.assert_allclose(y, P_Y, atol=1e-12)
        dx = max_pool2d_backward(pattern((1, 2, 2, 2), 3, 5, 2, 2), cache)
        np.testing.assert_allclose(dx, P_DX, atol=1e-12)

    def test_default_stride_and_argmax_index(self):
        x = np.array([[1.0, 5.0, 2.0, 0.0], [3.0, 4.0, 7.0, 1.0], [0.0, 0.0, 1.0, 1.0], [9.0, 0.0, 1.0, 2.0]])
        y, cache = max_pool2d_forward(x[None, None], 2)
        assert y[0, 0].tolist() == [[5.0, 7.0], [9.0, 2.0]]
        assert cache.argmax[0, 0].tolist() == [[1, 6], [12, 15]]

    def test_ties_pick_first_in_row_major_order(self):
        x = np.array([[[[2.0, 2.0], [2.0, 2.0]]]])
        _, cache = max_pool2d_forward(x, 2)
        assert cache.argmax.ravel().tolist() == [0]
        dx = max_pool2d_backward(np.array([[[[3.0]]]]), cache)
        assert dx[0, 0].tolist() == [[3.0, 0.0], [0.0, 0.0]]

    def test_ties_follow_row_major_not_column_major(self):
        _, cache = max_pool2d_forward(np.array([[[[0.0, 5.0], [5.0, 0.0]]]]), 2)
        assert cache.argmax.ravel().tolist() == [1]  # (0, 1) precedes (1, 0) in row-major order

    def test_gradient_routes_to_maxima_and_preserves_sum(self):
        x = np.random.default_rng(18).standard_normal((2, 3, 7, 9))
        y, cache = max_pool2d_forward(x, 3, 2)
        g = np.random.default_rng(19).standard_normal(y.shape)
        dx = max_pool2d_backward(g, cache)
        assert np.isclose(dx.sum(), g.sum())
        assert np.count_nonzero(dx) <= y.size
        np.testing.assert_allclose(
            np.take_along_axis(x.reshape(6, -1), cache.argmax.reshape(6, -1), 1), y.reshape(6, -1)
        )

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            max_pool2d_forward(np.zeros((2, 4, 4)), 2)
        _, cache = max_pool2d_forward(np.zeros((1, 1, 4, 4)), 2)
        with pytest.raises(ValueError):
            max_pool2d_backward(np.zeros((1, 1, 3, 2)), cache)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "conv.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "collections", "dataclasses", "numpy", "typing"}, (
        f"do not import {sorted(modules)}"
    )
