import ast
import math
from pathlib import Path

import numpy as np
import pytest
from init_norm import (
    BatchNormState,
    NormCache,
    NormGrads,
    activation_rms,
    batchnorm_forward,
    init_std,
    init_weight,
    layernorm_forward,
    norm_backward,
    rmsnorm_forward,
)

# Reference values computed once with torch 2.16 (float64): F.layer_norm (eps 1e-5), F.rms_norm (eps 1e-6) and
# F.batch_norm (training, momentum 0.1, eps 1e-5, then eval) on the inputs of `inputs()`, gradients by autograd.
# fmt: off
TORCH = {
    'ln_y': [[-0.932378469206, -0.26674950146, -1.258598098147, 0.514014223497, 0.994974311578, 0.51477736288], [0.321276801355, -0.107192796186, 0.369572917264, 1.759658371284, 0.500138639165, 0.377251896717], [-2.801604412042, -0.120598935813, 0.201013902865, 0.329818202545, -0.009671162758, 0.533012741692], [-0.989339109286, -0.119668507541, 0.415879465345, -0.776698583681, 0.930680415757, 0.340808059046]],
    'ln_dx': [[-0.394169927159, 0.123369988387, 0.146286981644, -1.479129882529, 0.504369168738, 1.099273670919], [0.278754131781, -0.269259310415, -0.076304089348, 0.303693722152, -0.348946829677, 0.112062375507], [0.213243048031, 0.052732792543, -0.648812104861, 0.524840356609, -0.168334289471, 0.026330197148], [-0.645733113773, 0.410331744338, -0.170103623344, -0.0018632193, 0.319157701455, 0.088210510625]],
    'ln_dgamma': [-1.675666078789, 2.542181900914, 0.465473340483, 1.176882695107, 3.087191765133, 1.86411507961],
    'ln_dbeta': [1.205320220481, 2.361923591924, 1.835675205872, 0.667232422365, -0.989616948444, 3.468954454226],
    'rms_y': [[0.808028363422, 0.04943498032, -1.211914607505, -0.796912913344, 0.023336006946, 0.271166818482], [1.592595573938, 0.132932947523, 0.148013666718, 0.689377844359, 0.055135798839, 0.116472045782], [-2.005481006862, 0.032154917204, 0.674531216365, 0.260389972463, 0.024640038566, 0.049198404728], [0.732565156441, 0.128981426205, -0.245647528556, -1.530152123713, 0.067253521115, 0.166767360691]],
    'rms_dx': [[-0.177803956062, 0.134957628564, 0.028782763233, -0.747526547854, 0.397930638329, 0.574695482076], [0.252640903589, -0.23799786294, -0.057503172721, 0.286236482814, -0.302725754899, 0.108430103019], [0.177177868829, 0.20041355821, -0.49375356973, 0.57387867783, -0.018469193306, 0.169712141213], [-0.382217696737, 0.245673976477, -0.086948433789, -0.008032535371, 0.216495968428, 0.061702678076]],
    'rms_dgamma': [-3.256145147947, 2.028511631531, 1.043039368742, 3.022843221439, 0.062784920519, 2.546779006775],
    'bn_y': [[-0.84390275394, -0.295960586691, -1.221919397425, 0.321401875262, -0.260943124855, 0.555363899185], [-0.052257508887, -0.12309102122, 0.206706509823, 1.59299625229, 0.477408416856, 0.301256128859], [-2.490497828731, -0.309846526621, 0.782953002572, 1.098254155056, -0.188548340408, 0.017508533817], [-0.651814642597, -0.107804164956, -0.404640154629, -0.849269943864, 0.830719538432, 0.547362274298]],
    'bn_dx': [[-0.287643328236, -0.060393618389, -0.043729452468, -0.546638018373, 3.655265400882, 0.318788064758], [0.542864511623, 0.017981545389, 0.058917200609, -0.107225466005, -6.850939995406, 0.416769356485], [0.207067787566, 0.054882420601, -0.060421901265, 0.463054376516, -1.539237588311, -0.18876288024], [-0.462288970953, -0.012470347601, 0.045234153124, 0.190809107863, 4.734912182835, -0.546794541003]],
    'bn_dgamma': [-2.157067300456, -0.147122277829, 0.679399175675, 2.494371088043, -0.555389319862, -0.690979927667],
    'bn_dbeta': [1.205320220481, 2.361923591924, 1.835675205872, 0.667232422365, -0.989616948444, 3.468954454226],
    'bn_running_mean': [0.075816501398, 0.181934890267, 0.028112090222, 0.073683738098, -0.018419874602, 0.121906547399],
    'bn_running_var': [1.864393046297, 1.083704711865, 1.160988339221, 1.426197182003, 0.901571714263, 0.941076567561],
    'bn_eval_y': [[-0.231725419846, -0.159157892533, -1.713666919266, -0.33602015216, 0.240169297947, 0.718836502418], [1.327535063698, 0.035760764907, 0.141337784603, 1.779234847062, 0.324631461512, 0.573445372655], [-3.474933976411, -0.174814950276, 0.889567219065, 0.956247805435, 0.248450746254, 0.411095424215], [0.146620061601, 0.05299742245, -0.652467600347, -2.283393829324, 0.365047740282, 0.714258266653]],
}
# fmt: on
SCHEMES = ["xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal"]


def inputs():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 6)) * 2 + 1
    gamma = rng.standard_normal(6)
    beta = rng.standard_normal(6)
    grad_y = rng.standard_normal((4, 6))
    return x, gamma, beta, grad_y


def fresh_state(c=6):
    return BatchNormState(np.zeros(c), np.ones(c))


def numeric_grad(f, arr, grad_y, h=1e-6):
    """Central-difference gradient of sum(grad_y * f(arr)) with respect to arr."""
    out = np.zeros_like(arr)
    for idx in np.ndindex(arr.shape):
        plus, minus = arr.copy(), arr.copy()
        plus[idx] += h
        minus[idx] -= h
        out[idx] = (np.sum(grad_y * f(plus)) - np.sum(grad_y * f(minus))) / (2 * h)
    return out


class TestInitStd:
    def test_formulas(self):
        assert init_std("xavier_uniform", 300, 100) == pytest.approx(math.sqrt(2 / 400))
        assert init_std("xavier_normal", 300, 100, gain=5 / 3) == pytest.approx(5 / 3 * math.sqrt(2 / 400))
        assert init_std("kaiming_normal", 4096, 11008, gain=math.sqrt(2)) == pytest.approx(math.sqrt(2 / 4096))
        assert init_std("kaiming_uniform", 512, 1) == pytest.approx(1 / math.sqrt(512))

    @pytest.mark.parametrize(
        ("scheme", "fan_in", "fan_out", "gain"),
        [
            ("he", 4, 4, 1.0),
            ("xavier_normal", 0, 4, 1.0),
            ("kaiming_normal", 4, 0, 1.0),
            ("xavier_uniform", 4, 4, 0),
            ("kaiming_normal", 4, 4, -1.0),
        ],
    )
    def test_rejects_invalid(self, scheme, fan_in, fan_out, gain):
        with pytest.raises(ValueError):
            init_std(scheme, fan_in, fan_out, gain)
        with pytest.raises(ValueError):
            init_weight(scheme, fan_in, fan_out, np.random.default_rng(0), gain)


class TestInitWeight:
    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_exact_draw_and_layout(self, scheme):
        w = init_weight(scheme, 7, 3, np.random.default_rng(5), gain=1.5)
        std = init_std(scheme, 7, 3, 1.5)
        rng = np.random.default_rng(5)
        if scheme.endswith("uniform"):
            want = rng.uniform(-math.sqrt(3) * std, math.sqrt(3) * std, size=(3, 7))
        else:
            want = std * rng.standard_normal((3, 7))
        assert w.shape == (3, 7)
        np.testing.assert_array_equal(w, want)

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_empirical_std(self, scheme):
        w = init_weight(scheme, 400, 600, np.random.default_rng(1), gain=math.sqrt(2))
        assert w.std() == pytest.approx(init_std(scheme, 400, 600, math.sqrt(2)), rel=0.01)
        if scheme.endswith("uniform"):
            assert np.abs(w).max() <= math.sqrt(3) * init_std(scheme, 400, 600, math.sqrt(2))

    def test_torch_linear_default_bound(self):
        # nn.Linear uses kaiming_uniform_(a=sqrt(5)): gain sqrt(1/3), so the bound is 1/sqrt(fan_in)
        w = init_weight("kaiming_uniform", 256, 512, np.random.default_rng(2), gain=math.sqrt(1 / 3))
        assert np.abs(w).max() <= 1 / 16
        assert np.abs(w).max() > 0.99 / 16


class TestActivationRms:
    def test_matches_an_explicit_loop(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((20, 5))
        ws = [rng.standard_normal((8, 5)), rng.standard_normal((4, 8))]
        got = activation_rms(x, ws, "tanh")
        h1 = np.tanh(x @ ws[0].T)
        h2 = np.tanh(h1 @ ws[1].T)
        np.testing.assert_allclose(got, [np.sqrt(np.mean(h1**2)), np.sqrt(np.mean(h2**2))])

    def test_he_keeps_relu_stack_alive_and_lecun_halves_the_second_moment(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((500, 256))
        he = [init_weight("kaiming_normal", 256, 256, rng, gain=math.sqrt(2)) for _ in range(30)]
        lecun = [w / math.sqrt(2) for w in he]
        rms_he = activation_rms(x, he, "relu")
        rms_lecun = activation_rms(x, lecun, "relu")
        assert 0.5 < rms_he[-1] < 2.0
        # same matrices scaled by 1/sqrt(2): ReLU is positively homogeneous, so the ratio is exactly 2**(-l/2)
        np.testing.assert_allclose(rms_lecun / rms_he, 2.0 ** (-np.arange(1, 31) / 2), rtol=1e-12)

    def test_orthogonal_linear_stack_preserves_rms(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal((50, 16))
        qs = [np.linalg.qr(rng.standard_normal((16, 16)))[0] for _ in range(10)]
        np.testing.assert_allclose(activation_rms(x, qs, "linear"), np.sqrt(np.mean(x**2)), rtol=1e-12)

    def test_rejects_invalid(self):
        x = np.ones((3, 4))
        with pytest.raises(ValueError):
            activation_rms(x, [np.ones((4, 4))], "gelu")
        with pytest.raises(ValueError):
            activation_rms(x, [], "relu")
        with pytest.raises(ValueError):
            activation_rms(x, [np.ones((4, 4)), np.ones((2, 3))], "relu")
        with pytest.raises(ValueError):
            activation_rms(np.ones(4), [np.ones((4, 4))], "relu")


class TestLayerNorm:
    def test_forward_and_backward_match_torch(self):
        x, gamma, beta, grad_y = inputs()
        y, cache = layernorm_forward(x, gamma, beta)
        np.testing.assert_allclose(y, TORCH["ln_y"], atol=1e-11)
        grads = norm_backward(grad_y, cache)
        assert isinstance(cache, NormCache) and isinstance(grads, NormGrads)
        np.testing.assert_allclose(grads.dx, TORCH["ln_dx"], atol=1e-11)
        np.testing.assert_allclose(grads.dgamma, TORCH["ln_dgamma"], atol=1e-11)
        np.testing.assert_allclose(grads.dbeta, TORCH["ln_dbeta"], atol=1e-11)

    def test_dx_matches_central_differences_on_3d_input(self):
        rng = np.random.default_rng(7)
        x, gamma, beta = rng.standard_normal((2, 3, 5)), rng.standard_normal(5), rng.standard_normal(5)
        grad_y = rng.standard_normal((2, 3, 5))
        grads = norm_backward(grad_y, layernorm_forward(x, gamma, beta)[1])
        want = numeric_grad(lambda t: layernorm_forward(t, gamma, beta)[0], x, grad_y)
        np.testing.assert_allclose(grads.dx, want, atol=1e-7)
        np.testing.assert_allclose(
            grads.dgamma, np.sum(grad_y * layernorm_forward(x, np.ones(5), np.zeros(5))[0], (0, 1))
        )

    def test_rows_are_standardized_and_scale_invariant(self):
        x = np.random.default_rng(8).normal(3, 5, (10, 64))
        y = layernorm_forward(x, np.ones(64), np.zeros(64))[0]
        np.testing.assert_allclose(y.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(y.var(axis=1), 1, rtol=1e-5)
        np.testing.assert_allclose(layernorm_forward(100 * x, np.ones(64), np.zeros(64))[0], y, atol=1e-6)

    def test_dx_is_orthogonal_to_ones_and_x_hat(self):
        x, gamma, beta, grad_y = inputs()
        cache = layernorm_forward(x, gamma, beta, eps=1e-12)[1]  # exact only as eps -> 0
        dx = norm_backward(grad_y, cache).dx
        np.testing.assert_allclose(dx.sum(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(np.sum(dx * cache.x_hat, axis=1), 0, atol=1e-9)

    def test_rejects_invalid(self):
        x, gamma, beta, grad_y = inputs()
        with pytest.raises(ValueError):
            layernorm_forward(x, gamma[:5], beta)
        with pytest.raises(ValueError):
            layernorm_forward(x, gamma, beta, eps=0.0)
        with pytest.raises(ValueError):
            norm_backward(np.ones((4, 5)), layernorm_forward(x, gamma, beta)[1])
        bad = grad_y.copy()
        bad[0, 0] = np.nan
        with pytest.raises(ValueError):
            norm_backward(bad, layernorm_forward(x, gamma, beta)[1])
        with pytest.raises(ValueError):
            layernorm_forward(5.0, [1.0], [0.0])

    def test_single_vector_matches_batched_row(self):
        x, gamma, beta, _ = inputs()
        np.testing.assert_allclose(layernorm_forward(x[2], gamma, beta)[0], layernorm_forward(x, gamma, beta)[0][2])
        np.testing.assert_allclose(rmsnorm_forward(x[2], gamma)[0], rmsnorm_forward(x, gamma)[0][2])


class TestRmsNorm:
    def test_forward_and_backward_match_torch(self):
        x, gamma, _, grad_y = inputs()
        y, cache = rmsnorm_forward(x, gamma)
        np.testing.assert_allclose(y, TORCH["rms_y"], atol=1e-11)
        grads = norm_backward(grad_y, cache)
        np.testing.assert_allclose(grads.dx, TORCH["rms_dx"], atol=1e-11)
        np.testing.assert_allclose(grads.dgamma, TORCH["rms_dgamma"], atol=1e-11)
        assert grads.dbeta is None

    def test_dx_matches_central_differences(self):
        rng = np.random.default_rng(9)
        x, gamma, grad_y = rng.standard_normal((3, 7)), rng.standard_normal(7), rng.standard_normal((3, 7))
        grads = norm_backward(grad_y, rmsnorm_forward(x, gamma, eps=1e-3)[1])
        want = numeric_grad(lambda t: rmsnorm_forward(t, gamma, eps=1e-3)[0], x, grad_y)
        np.testing.assert_allclose(grads.dx, want, atol=1e-7)

    def test_unit_rms_and_no_centering(self):
        x = np.random.default_rng(10).normal(3, 1, (5, 32))
        y = rmsnorm_forward(x, np.ones(32))[0]
        np.testing.assert_allclose(np.sqrt(np.mean(y**2, axis=1)), 1, rtol=1e-6)
        assert np.all(y.mean(axis=1) > 0.9)  # mean is not removed, unlike LayerNorm
        np.testing.assert_allclose(rmsnorm_forward(-x, np.ones(32))[0], -y)

    def test_rejects_invalid(self):
        with pytest.raises(ValueError):
            rmsnorm_forward(np.ones((2, 3)), np.ones(4))
        with pytest.raises(ValueError):
            rmsnorm_forward(np.ones((2, 3)), np.ones(3), eps=-1e-6)
        with pytest.raises(ValueError):
            rmsnorm_forward(2.0, [1.0])


class TestBatchNorm:
    def test_training_matches_torch(self):
        x, gamma, beta, grad_y = inputs()
        y, state, cache = batchnorm_forward(x, gamma, beta, fresh_state(), training=True)
        np.testing.assert_allclose(y, TORCH["bn_y"], atol=1e-11)
        np.testing.assert_allclose(state.running_mean, TORCH["bn_running_mean"], atol=1e-11)
        np.testing.assert_allclose(state.running_var, TORCH["bn_running_var"], atol=1e-11)
        grads = norm_backward(grad_y, cache)
        np.testing.assert_allclose(grads.dx, TORCH["bn_dx"], atol=1e-10)
        np.testing.assert_allclose(grads.dgamma, TORCH["bn_dgamma"], atol=1e-11)
        np.testing.assert_allclose(grads.dbeta, TORCH["bn_dbeta"], atol=1e-11)

    def test_eval_uses_running_statistics(self):
        x, gamma, beta, _ = inputs()
        state = batchnorm_forward(x, gamma, beta, fresh_state(), training=True)[1]
        y, same, cache = batchnorm_forward(x, gamma, beta, state, training=False)
        np.testing.assert_allclose(y, TORCH["bn_eval_y"], atol=1e-11)
        assert same is state and cache is None

    def test_dx_matches_central_differences(self):
        rng = np.random.default_rng(11)
        x, gamma, beta, grad_y = rng.standard_normal((5, 3)), rng.standard_normal(3), rng.standard_normal(3), None
        grad_y = rng.standard_normal((5, 3))
        cache = batchnorm_forward(x, gamma, beta, fresh_state(3), training=True)[2]
        want = numeric_grad(lambda t: batchnorm_forward(t, gamma, beta, fresh_state(3), True)[0], x, grad_y)
        np.testing.assert_allclose(norm_backward(grad_y, cache).dx, want, atol=1e-7)

    def test_training_output_depends_on_the_batch_but_eval_does_not(self):
        rng = np.random.default_rng(12)
        a, b = rng.standard_normal((8, 4)), rng.normal(2, 3, (8, 4))
        g, z = np.ones(4), np.zeros(4)
        row_in_a = batchnorm_forward(a, g, z, fresh_state(4), True)[0][0]
        row_in_b = batchnorm_forward(np.vstack([a[:1], b]), g, z, fresh_state(4), True)[0][0]
        assert not np.allclose(row_in_a, row_in_b)
        state = BatchNormState(np.full(4, 0.5), np.full(4, 2.0))
        eval_a = batchnorm_forward(a, g, z, state, False)[0][0]
        eval_b = batchnorm_forward(np.vstack([a[:1], b]), g, z, state, False)[0][0]
        np.testing.assert_array_equal(eval_a, eval_b)

    def test_dx_sums_to_zero_per_feature(self):
        x, gamma, beta, grad_y = inputs()
        cache = batchnorm_forward(x, gamma, beta, fresh_state(), True)[2]
        np.testing.assert_allclose(norm_backward(grad_y, cache).dx.sum(axis=0), 0, atol=1e-12)

    def test_momentum_extremes(self):
        x, gamma, beta, _ = inputs()
        start = BatchNormState(np.full(6, 3.0), np.full(6, 4.0))
        kept = batchnorm_forward(x, gamma, beta, start, True, momentum=0.0)[1]
        np.testing.assert_array_equal(kept.running_mean, start.running_mean)
        replaced = batchnorm_forward(x, gamma, beta, start, True, momentum=1.0)[1]
        np.testing.assert_allclose(replaced.running_mean, x.mean(axis=0))
        np.testing.assert_allclose(replaced.running_var, x.var(axis=0, ddof=1))

    def test_does_not_mutate_state_or_inputs(self):
        x, gamma, beta, grad_y = inputs()
        state = fresh_state()
        copies = [a.copy() for a in (x, gamma, beta, grad_y)]
        _, new_state, cache = batchnorm_forward(x, gamma, beta, state, True)
        norm_backward(grad_y, cache)
        np.testing.assert_array_equal(state.running_mean, np.zeros(6))
        np.testing.assert_array_equal(state.running_var, np.ones(6))
        for a, c in zip((x, gamma, beta, grad_y), copies, strict=True):
            np.testing.assert_array_equal(a, c)
        assert new_state is not state

    def test_rejects_invalid(self):
        x, gamma, beta, _ = inputs()
        with pytest.raises(ValueError):
            batchnorm_forward(x[:1], gamma, beta, fresh_state(), True)
        with pytest.raises(ValueError):
            batchnorm_forward(x, gamma, beta, fresh_state(), True, momentum=1.5)
        with pytest.raises(ValueError):
            batchnorm_forward(x, gamma, beta, fresh_state(), True, momentum=-0.1)
        with pytest.raises(ValueError):
            batchnorm_forward(x, gamma, beta, fresh_state(), True, eps=0.0)
        with pytest.raises(ValueError):
            batchnorm_forward(x, gamma, beta, fresh_state(5), False)
        with pytest.raises(ValueError):
            batchnorm_forward(x[0], gamma, beta, fresh_state(), True)

    def test_single_row_is_allowed_in_eval(self):
        x, gamma, beta, _ = inputs()
        y = batchnorm_forward(x[:1], gamma, beta, fresh_state(), False)[0]
        np.testing.assert_allclose(y, x[:1] / np.sqrt(1 + 1e-5) * gamma + beta)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "init_norm.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    allowed = {"__future__", "collections", "dataclasses", "math", "numpy", "typing"}
    assert modules <= allowed, f"do not import {sorted(modules)}"
