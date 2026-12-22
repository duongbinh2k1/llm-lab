import ast
from pathlib import Path

import numpy as np
import pytest
from activations import (
    SwiGLUCache,
    SwiGLUGrads,
    dead_unit_mask,
    ffn_param_count,
    gelu,
    gelu_grad,
    sigmoid,
    silu,
    silu_grad,
    swiglu_backward,
    swiglu_forward,
    swiglu_hidden_dim,
)

# Reference values computed once with torch 2.16 (float64): torch.nn.functional.gelu / silu and autograd.
PTS = [-6.0, -3.0, -1.0, -0.5, 0.0, 0.3, 1.0, 2.5, 6.0]
# fmt: off
TORCH = {
    ("gelu", "none"): [-5.919525869479969e-09, -0.00404969409489031, -0.15865525393145702, -0.15426876936299344, 0.0,
                       0.1853734266566858, 0.841344746068543, 2.4844758366855597, 5.999999994080474],
    ("grad", "none"): [-3.546870945402639e-08, -0.01194564720418392, -0.08331547058768635, 0.13250487534383712, 0.5,
                       0.7323277668271099, 1.0833154705876864, 1.037611085908145, 1.0000000354687093],
    ("gelu", "tanh"): [-8.43964897967453e-11, -0.0036373920817729943, -0.1588080093917233, -0.15428599017485606, 0.0,
                       0.18537092354275922, 0.8411919906082768, 2.484915733910001, 5.9999999999156035],
    ("grad", "tanh"): [-7.709976012946757e-10, -0.011584166630969516, -0.08296408384578258, 0.13263009646535762, 0.5,
                       0.7322954516388018, 1.0829640838457826, 1.037951576212666, 1.0000000007709977],
    ("silu", ""): [-0.014835738939808647, -0.14227761953270035, -0.2689414213699951, -0.1887703343990727, 0.0,
                   0.1723327550434977, 0.7310585786300049, 2.3103545499468914, 5.985164261060192],
    ("silu_grad", ""): [-0.012326432591525513, -0.08810410601516962, 0.07232948812851325, 0.2600388126973482, 0.5,
                        0.6477800103188829, 0.9276705118714869, 1.0994011113415267, 1.0123264325915249],
}
SWIGLU_OUT = [[0.027773581016, 0.008325233796], [1.31068077095, 3.011109249634], [-1.192027955052, -1.259897653865]]
SWIGLU_GRADS = {
    "dx": [[0.246795507444, -0.378656767387, -0.166148150194, 0.512938883022],
           [0.501119436221, -0.608859389445, -0.459819786532, 0.311175353441],
           [2.390677573811, 2.857840839816, 3.406411937239, 5.999559035723]],
    "dw_gate": [[0.385317750222, -0.026926795888, 0.228096779829, 2.29782716265, -0.452397654638],
                [0.535248589262, -0.955033433032, 0.284040574761, 4.199818403681, -0.698929935139],
                [0.076393385611, -2.12186528265, 0.069000040671, 2.089873662134, -0.26194130806],
                [-0.150546758926, -0.93891722477, -0.087629945401, -0.100955430305, 0.100377044224]],
    "dw_up": [[-1.349361798661, -0.196690066685, 0.357597465661, 0.706360249208, -0.389261404121],
              [-2.406827897375, -0.426148146264, 0.503315586688, 1.288647602356, -0.747967780439],
              [-1.086682900182, -0.394217478312, 0.201169954279, 0.74967823738, -0.365801133749],
              [0.122020089576, -0.082267281438, -0.091899493007, 0.006669257697, 0.005140933455]],
    "dw_down": [[-2.399344044744, -1.07730854325], [0.809601490711, 0.370438697119],
                [2.438993169412, -0.413283145547], [0.949289660735, 0.725941444724],
                [0.687507725411, 0.955171004818]],
}
# fmt: on
NO_OVERFLOW = {"over": "raise", "invalid": "raise", "divide": "raise"}


def swiglu_inputs():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 4))
    w_gate = rng.standard_normal((4, 5))
    w_up = rng.standard_normal((4, 5))
    w_down = rng.standard_normal((5, 2))
    grad_out = rng.standard_normal((3, 2))
    return x, w_gate, w_up, w_down, grad_out


def central_diff(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


class TestSigmoid:
    def test_matches_definition_and_symmetry(self):
        x = np.linspace(-20, 20, 81)
        np.testing.assert_allclose(sigmoid(x), 1 / (1 + np.exp(-x)), rtol=1e-14)
        np.testing.assert_allclose(sigmoid(-x), 1 - sigmoid(x), atol=1e-15)

    def test_extremes_without_overflow(self):
        with np.errstate(**NO_OVERFLOW):
            s = sigmoid(np.array([-1000.0, 1000.0]))
        np.testing.assert_array_equal(s, [0.0, 1.0])


class TestGelu:
    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_values_and_grad_match_torch(self, approximate):
        np.testing.assert_allclose(gelu(PTS, approximate), TORCH[("gelu", approximate)], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(gelu_grad(PTS, approximate), TORCH[("grad", approximate)], rtol=1e-12, atol=1e-15)

    @pytest.mark.parametrize("approximate", ["none", "tanh"])
    def test_grad_matches_central_differences(self, approximate):
        x = np.random.default_rng(2).normal(0, 2, 50)
        want = central_diff(lambda t: gelu(t, approximate), x)
        np.testing.assert_allclose(gelu_grad(x, approximate), want, atol=1e-8)

    def test_default_is_exact(self):
        np.testing.assert_array_equal(gelu(PTS), gelu(PTS, "none"))
        np.testing.assert_array_equal(gelu_grad(PTS), gelu_grad(PTS, "none"))

    def test_tanh_approximation_is_close_but_not_equal(self):
        x = np.linspace(-6, 6, 12001)
        diff = np.abs(gelu(x) - gelu(x, "tanh"))
        assert 4e-4 < diff.max() < 5e-4

    def test_minimum_and_non_monotonic_region(self):
        x = np.linspace(-3, 0, 30001)
        y = gelu(x)
        assert y.min() == pytest.approx(-0.16997, abs=1e-5)
        assert x[np.argmin(y)] == pytest.approx(-0.7518, abs=1e-3)
        assert gelu_grad([-1.0])[0] < 0 < gelu_grad([-0.5])[0]

    def test_keeps_shape(self):
        x = np.arange(-3.0, 3.0).reshape(2, 3)
        assert gelu(x).shape == (2, 3)
        assert gelu_grad(x, "tanh").shape == (2, 3)

    def test_rejects_unknown_approximation(self):
        with pytest.raises(ValueError):
            gelu(PTS, "erf")
        with pytest.raises(ValueError):
            gelu_grad(PTS, "sigmoid")

    def test_rejects_non_finite_or_empty(self):
        for fn in (sigmoid, silu, silu_grad, gelu, gelu_grad):
            for bad in ([0.0, np.nan], [np.inf], []):
                with pytest.raises(ValueError):
                    fn(bad)
        with pytest.raises(ValueError):
            dead_unit_mask([[0.0, np.nan]])


class TestSilu:
    def test_values_and_grad_match_torch(self):
        np.testing.assert_allclose(silu(PTS), TORCH[("silu", "")], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(silu_grad(PTS), TORCH[("silu_grad", "")], rtol=1e-12, atol=1e-15)

    def test_grad_matches_central_differences(self):
        x = np.random.default_rng(3).normal(0, 3, 50)
        np.testing.assert_allclose(silu_grad(x), central_diff(silu, x), atol=1e-8)

    def test_large_inputs_without_overflow(self):
        with np.errstate(**NO_OVERFLOW):
            y = silu(np.array([-1000.0, 1000.0]))
            g = silu_grad(np.array([-1000.0, 1000.0]))
        np.testing.assert_allclose(y, [0.0, 1000.0], atol=1e-300)
        np.testing.assert_allclose(g, [0.0, 1.0], atol=1e-300)

    def test_minimum(self):
        x = np.linspace(-3, 0, 30001)
        assert silu(x).min() == pytest.approx(-0.27846, abs=1e-5)


class TestSwiGLU:
    def test_forward_matches_torch(self):
        x, wg, wu, wd, _ = swiglu_inputs()
        out, cache = swiglu_forward(x, wg, wu, wd)
        np.testing.assert_allclose(out, SWIGLU_OUT, atol=1e-11)
        assert isinstance(cache, SwiGLUCache)
        np.testing.assert_allclose(cache.gate_pre, x @ wg)
        np.testing.assert_allclose(cache.up, x @ wu)

    def test_backward_matches_torch(self):
        x, wg, wu, wd, go = swiglu_inputs()
        grads = swiglu_backward(go, swiglu_forward(x, wg, wu, wd)[1])
        assert isinstance(grads, SwiGLUGrads)
        for name, want in SWIGLU_GRADS.items():
            np.testing.assert_allclose(getattr(grads, name), want, atol=1e-11, err_msg=name)

    @pytest.mark.parametrize("which", [0, 1, 2, 3])
    def test_backward_matches_central_differences(self, which):
        rng = np.random.default_rng([4, which])
        args = [rng.standard_normal((6, 3)), rng.standard_normal((3, 7)), rng.standard_normal((3, 7))]
        args.append(rng.standard_normal((7, 4)))
        go = rng.standard_normal((6, 4))
        grads = swiglu_backward(go, swiglu_forward(*args)[1])
        got = [grads.dx, grads.dw_gate, grads.dw_up, grads.dw_down][which]
        want = np.zeros_like(args[which])
        h = 1e-6
        for idx in np.ndindex(want.shape):
            plus = [a.copy() for a in args]
            minus = [a.copy() for a in args]
            plus[which][idx] += h
            minus[which][idx] -= h
            f_plus = np.sum(go * swiglu_forward(*plus)[0])
            f_minus = np.sum(go * swiglu_forward(*minus)[0])
            want[idx] = (f_plus - f_minus) / (2 * h)
        np.testing.assert_allclose(got, want, atol=1e-7)

    def test_backward_is_linear_in_grad_out(self):
        x, wg, wu, wd, go = swiglu_inputs()
        cache = swiglu_forward(x, wg, wu, wd)[1]
        a, b = swiglu_backward(go, cache), swiglu_backward(3 * go, cache)
        np.testing.assert_allclose(b.dw_gate, 3 * a.dw_gate)
        np.testing.assert_allclose(b.dx, 3 * a.dx)

    def test_does_not_mutate_and_cache_holds_copies(self):
        x, wg, wu, wd, go = swiglu_inputs()
        originals = [a.copy() for a in (x, wg, wu, wd, go)]
        cache = swiglu_forward(x, wg, wu, wd)[1]
        before = swiglu_backward(go, cache)
        for a, orig in zip((x, wg, wu, wd, go), originals, strict=True):
            np.testing.assert_array_equal(a, orig)
        x[:] = 0.0
        wd[:] = 0.0
        after = swiglu_backward(go, cache)
        np.testing.assert_array_equal(after.dw_up, before.dw_up)
        np.testing.assert_array_equal(after.dx, before.dx)
        wg[:] = 0.0
        wu[:] = 0.0
        np.testing.assert_array_equal(swiglu_backward(go, cache).dx, before.dx)

    @pytest.mark.parametrize(
        "shapes",
        [((3, 4), (4, 5), (4, 6), (5, 2)), ((3, 4), (3, 5), (3, 5), (5, 2)), ((3, 4), (4, 5), (4, 5), (6, 2))],
    )
    def test_rejects_mismatched_shapes(self, shapes):
        arrays = [np.ones(s) for s in shapes]
        with pytest.raises(ValueError):
            swiglu_forward(*arrays)

    def test_rejects_non_matrix_or_non_finite_input(self):
        with pytest.raises(ValueError):
            swiglu_forward(np.ones(4), np.ones((4, 5)), np.ones((4, 5)), np.ones((5, 2)))
        x, wg, wu, wd, _ = swiglu_inputs()
        wd[0, 0] = np.nan
        with pytest.raises(ValueError):
            swiglu_forward(x, wg, wu, wd)

    def test_rejects_bad_grad_out(self):
        x, wg, wu, wd, _ = swiglu_inputs()
        cache = swiglu_forward(x, wg, wu, wd)[1]
        with pytest.raises(ValueError):
            swiglu_backward(np.ones((3, 3)), cache)
        with pytest.raises(ValueError):
            swiglu_backward(np.full((3, 2), np.inf), cache)


class TestHiddenDim:
    @pytest.mark.parametrize(
        ("d_model", "multiple_of", "mult", "want"),
        [
            (4096, 256, None, 11008),  # Llama 2 7B
            (5120, 256, None, 13824),  # Llama 2 13B
            (4096, 1024, 1.3, 14336),  # Llama 3 8B
            (8192, 4096, 1.3, 28672),  # Llama 3 70B
            (3, 5, None, 10),
        ],
    )
    def test_known_sizes(self, d_model, multiple_of, mult, want):
        assert swiglu_hidden_dim(d_model, multiple_of, mult) == want

    def test_truncates_before_rounding(self):
        # 8 * 100 / 3 = 266.67 -> 266; 0.5 * 266 = 133; rounded up to a multiple of 7 -> 133
        assert swiglu_hidden_dim(100, 7, 0.5) == 133
        assert swiglu_hidden_dim(100, 1) == 266
        # int(1.3 * 266) = 345, while 1.3 * 266.67 would give 346
        assert swiglu_hidden_dim(100, 1, 1.3) == 345

    @pytest.mark.parametrize(
        ("d_model", "multiple_of", "mult"), [(0, 256, None), (64, 0, None), (64, 8, 0.0), (64, 8, -1.3)]
    )
    def test_rejects_invalid(self, d_model, multiple_of, mult):
        with pytest.raises(ValueError):
            swiglu_hidden_dim(d_model, multiple_of, mult)


class TestParamCount:
    def test_plain_and_gated(self):
        assert ffn_param_count(768, 3072, gated=False) == 2 * 768 * 3072
        assert ffn_param_count(4096, 11008, gated=True) == 135_266_304

    def test_gated_two_thirds_width_matches_plain(self):
        # Shazeer (2020): d_ff 3072 -> 2048 keeps the parameter count of the T5 base FFN
        assert ffn_param_count(768, 2048, gated=True) == ffn_param_count(768, 3072, gated=False)

    def test_bias(self):
        assert ffn_param_count(10, 40, gated=False, bias=True) == 2 * 10 * 40 + 40 + 10
        assert ffn_param_count(10, 40, gated=True, bias=True) == 3 * 10 * 40 + 2 * 40 + 10

    def test_rejects_invalid(self):
        with pytest.raises(ValueError):
            ffn_param_count(0, 10, gated=False)
        with pytest.raises(ValueError):
            ffn_param_count(10, 0, gated=True)


class TestDeadUnits:
    def test_mask(self):
        z = np.array([[1.0, -1.0, 0.0, -2.0], [-1.0, -3.0, 0.0, 0.5]])
        np.testing.assert_array_equal(dead_unit_mask(z), [False, True, True, False])

    def test_rejects_non_matrix(self):
        with pytest.raises(ValueError):
            dead_unit_mask(np.ones(3))
        with pytest.raises(ValueError):
            dead_unit_mask(np.ones((0, 3)))


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "activations.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "math", "numpy", "typing"}, f"do not import {sorted(modules)}"
