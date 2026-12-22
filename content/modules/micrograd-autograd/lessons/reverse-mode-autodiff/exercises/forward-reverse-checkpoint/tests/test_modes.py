import ast
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from modes import (
    GradResult,
    JacobianResult,
    best_segment,
    checkpointed_grad,
    forward,
    hvp,
    jacobian,
    jvp,
    vjp,
)


def network(seed, widths):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(widths[i + 1], widths[i])) / np.sqrt(widths[i]) for i in range(len(widths) - 1)]


def vec(seed, n):
    return np.random.default_rng(seed).normal(size=n)


WS = network(0, [5, 7, 6, 3])
X = vec(1, 5)


def loss(ws, x):
    return 0.5 * float(np.sum(forward(ws, x) ** 2))


def fd_jacobian(fn, x, h=1e-6):
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        cols.append((fn(x + e) - fn(x - e)) / (2 * h))
    return np.stack(cols, axis=-1)


def grad_x(ws, x):
    return vjp(ws, x, forward(ws, x))[1]  # dL/dx = Jᵀ f(x)


# torch 2.16 float64: torch.autograd.functional.hvp(L, X, vec(9, 5)) with L = 0.5 * ||f(x)||^2 on WS.
TORCH_HVP = [-0.0377055841946861, 0.1752186632231966, -0.13200701026181358, 0.05087033425056908, 0.07572044695717431]


class TestJvpVjp:
    def test_jvp_value_and_tangent(self):
        v = vec(3, 5)
        y, t = jvp(WS, X, v)
        h = X
        for w in WS:
            h = np.tanh(w @ h)
        np.testing.assert_allclose(y, h)
        np.testing.assert_allclose(t, fd_jacobian(lambda z: forward(WS, z), X) @ v, rtol=1e-6, atol=1e-9)

    def test_vjp_value_and_cotangent(self):
        u = vec(4, 3)
        y, g = vjp(WS, X, u)
        np.testing.assert_allclose(y, forward(WS, X))
        np.testing.assert_allclose(g, u @ fd_jacobian(lambda z: forward(WS, z), X), rtol=1e-6, atol=1e-9)

    def test_vjp_on_square_layers(self):
        ws = network(41, [4, 4, 4])
        x, u = vec(42, 4), vec(43, 4)
        np.testing.assert_allclose(vjp(ws, x, u)[1], u @ fd_jacobian(lambda z: forward(ws, z), x), rtol=1e-6, atol=1e-9)

    def test_duality_u_jv_equals_jtu_v(self):
        for seed in range(5):
            v, u = vec(10 + seed, 5), vec(20 + seed, 3)
            assert u @ jvp(WS, X, v)[1] == pytest.approx(vjp(WS, X, u)[1] @ v, rel=1e-12)

    def test_linear_in_the_direction(self):
        v1, v2 = vec(5, 5), vec(6, 5)
        np.testing.assert_allclose(jvp(WS, X, 2 * v1 - v2)[1], 2 * jvp(WS, X, v1)[1] - jvp(WS, X, v2)[1], atol=1e-12)

    def test_vector_inputs_only(self):
        with pytest.raises(ValueError):
            jvp(WS, np.ones((2, 5)), np.ones((2, 5)))
        with pytest.raises(ValueError):
            jvp(WS, X, np.ones(4))
        with pytest.raises(ValueError):
            vjp(WS, X, np.ones(5))

    def test_does_not_mutate_inputs(self):
        ws = [w.copy() for w in WS]
        x, v = X.copy(), vec(7, 5)
        v0 = v.copy()
        jvp(ws, x, v)
        vjp(ws, x, vec(8, 3))
        hvp(ws, x, v)
        checkpointed_grad(ws, x, 2)
        np.testing.assert_array_equal(x, X)
        np.testing.assert_array_equal(v, v0)
        for w, w0 in zip(ws, WS):
            np.testing.assert_array_equal(w, w0)


class TestJacobian:
    @pytest.mark.parametrize("mode", ["forward", "reverse", "auto"])
    def test_matches_finite_differences(self, mode):
        res = jacobian(WS, X, mode)
        assert isinstance(res, JacobianResult)
        assert res.matrix.shape == (3, 5)
        np.testing.assert_allclose(res.matrix, fd_jacobian(lambda z: forward(WS, z), X), rtol=1e-6, atol=1e-9)

    def test_pass_counts(self):
        assert jacobian(WS, X, "forward").passes == 5
        assert jacobian(WS, X, "reverse").passes == 3
        assert jacobian(WS, X, "auto").passes == 3

    def test_auto_picks_forward_for_tall_jacobians(self):
        ws = network(1, [2, 8, 9])
        res = jacobian(ws, vec(2, 2), "auto")
        assert res.passes == 2 and res.matrix.shape == (9, 2)

    def test_auto_tie_goes_to_reverse(self, monkeypatch):
        import modes

        ws = network(2, [4, 6, 4])
        calls = []
        original = modes.vjp
        monkeypatch.setattr(modes, "vjp", lambda *a: calls.append(1) or original(*a))
        res = jacobian(ws, vec(3, 4), "auto")
        np.testing.assert_allclose(res.matrix, jacobian(ws, vec(3, 4), "forward").matrix, atol=1e-14)
        assert res.passes == 4 and len(calls) == 4

    def test_forward_mode_uses_jvp(self, monkeypatch):
        import modes

        calls = []
        original = modes.jvp
        monkeypatch.setattr(modes, "jvp", lambda *a: calls.append(1) or original(*a))
        assert jacobian(WS, X, "forward").passes == 5 and len(calls) == 5

    def test_forward_and_reverse_agree_exactly_enough(self):
        np.testing.assert_allclose(jacobian(WS, X, "forward").matrix, jacobian(WS, X, "reverse").matrix, atol=1e-14)

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError):
            jacobian(WS, X, "sideways")


class TestHvp:
    def test_matches_torch_exactly(self):
        # A finite-difference hvp is accurate to ~1e-10 only, and its fixed step breaks at a large scale of v.
        v = vec(9, 5)
        np.testing.assert_allclose(hvp(WS, X, v), TORCH_HVP, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(hvp(WS, X, 1e6 * v), 1e6 * np.array(TORCH_HVP), rtol=1e-12)

    def test_matches_finite_differences_of_the_gradient(self):
        v = vec(9, 5)
        h = 1e-5
        fd = (grad_x(WS, X + h * v) - grad_x(WS, X - h * v)) / (2 * h)
        np.testing.assert_allclose(hvp(WS, X, v), fd, rtol=1e-6, atol=1e-9)

    def test_columns_build_a_symmetric_hessian(self):
        H = np.stack([hvp(WS, X, e) for e in np.eye(5)], axis=1)
        np.testing.assert_allclose(H, H.T, atol=1e-12)
        np.testing.assert_allclose(H, fd_jacobian(lambda z: grad_x(WS, z), X), rtol=1e-5, atol=1e-8)

    def test_quadratic_form_matches_second_difference(self):
        v = vec(11, 5)
        h = 1e-4
        second = (loss(WS, X + h * v) - 2 * loss(WS, X) + loss(WS, X - h * v)) / h**2
        assert v @ hvp(WS, X, v) == pytest.approx(second, rel=1e-5)

    def test_is_not_gauss_newton(self):
        # Gauss-Newton keeps only Jᵀ J v; the true Hessian also has the curvature of tanh.
        v = vec(12, 5)
        J = jacobian(WS, X).matrix
        assert np.linalg.norm(hvp(WS, X, v) - J.T @ (J @ v)) > 1e-3

    def test_single_linear_like_layer(self):
        # Tiny inputs: tanh(Wx) ~ Wx, so H ~ WᵀW.
        w = network(13, [3, 4])
        x = 1e-7 * vec(14, 3)
        v = vec(15, 3)
        np.testing.assert_allclose(hvp(w, x, v), w[0].T @ w[0] @ v, rtol=1e-6)

    def test_rejects_bad_direction(self):
        with pytest.raises(ValueError):
            hvp(WS, X, np.ones(3))


DEEP = network(21, [6] * 13)  # 12 layers
XB = np.random.default_rng(22).normal(size=(4, 6))


class TestCheckpointing:
    def test_plain_gradients_match_finite_differences(self):
        res = checkpointed_grad(WS, X)
        assert isinstance(res, GradResult)
        np.testing.assert_allclose(res.grad_x, grad_x(WS, X), atol=1e-12)
        for i, w in enumerate(WS):

            def f(wi, i=i, shape=w.shape):
                ws = list(WS)
                ws[i] = wi.reshape(shape)
                return np.array(loss(ws, X))

            fd = fd_jacobian(f, w.ravel()).reshape(w.shape)
            np.testing.assert_allclose(res.grad_ws[i], fd, rtol=1e-6, atol=1e-9)

    def test_batched_gradients_sum_over_rows(self):
        res = checkpointed_grad(DEEP, XB)
        assert res.grad_x.shape == XB.shape
        per_row = [checkpointed_grad(DEEP, row) for row in XB]
        np.testing.assert_allclose(res.grad_x, np.stack([r.grad_x for r in per_row]), atol=1e-12)
        for i in range(len(DEEP)):
            np.testing.assert_allclose(res.grad_ws[i], sum(r.grad_ws[i] for r in per_row), atol=1e-12)

    @pytest.mark.parametrize("segment", [1, 2, 3, 4, 5, 7, 12])
    def test_checkpointed_equals_plain(self, segment):
        plain = checkpointed_grad(DEEP, XB)
        ck = checkpointed_grad(DEEP, XB, segment)
        np.testing.assert_allclose(ck.grad_x, plain.grad_x, atol=1e-13)
        assert len(ck.grad_ws) == 12
        for a, b in zip(ck.grad_ws, plain.grad_ws):
            assert a.shape == b.shape
            np.testing.assert_allclose(a, b, atol=1e-13)

    def test_plain_counts(self):
        res = checkpointed_grad(DEEP, XB)
        assert (res.peak_stored, res.layer_evals) == (13, 12)

    @pytest.mark.parametrize("segment", [1, 2, 3, 4, 5, 7, 12])
    def test_checkpoint_counts(self, segment):
        res = checkpointed_grad(DEEP, XB, segment)
        assert res.peak_stored == math.ceil(12 / segment) + segment
        assert res.layer_evals == 24

    def test_counts_layer_calls_honestly(self, monkeypatch):
        import modes

        calls = []
        original = modes.layer
        monkeypatch.setattr(modes, "layer", lambda w, h: calls.append(1) or original(w, h))
        res = checkpointed_grad(DEEP, XB, 4)
        assert len(calls) == res.layer_evals == 24

    def test_rejects_bad_shapes(self):
        with pytest.raises(ValueError):
            checkpointed_grad(WS, np.ones(4))
        with pytest.raises(ValueError):
            checkpointed_grad([np.ones((3, 5)), np.ones((2, 4))], X)
        with pytest.raises(ValueError):
            checkpointed_grad([], X)

    def test_rejects_bad_segment(self):
        for bad in (0, 13, -1, 2.0, True):
            with pytest.raises(ValueError):
                checkpointed_grad(DEEP, XB, bad)

    def test_sqrt_segments_save_measured_memory(self):
        ws = network(31, [64] * 65)  # 64 layers
        xb = np.random.default_rng(32).normal(size=(1024, 64))  # one activation = 512 KiB; measured ratio 0.38
        peaks = {}
        for segment in (None, 8):
            tracemalloc.start()
            checkpointed_grad(ws, xb, segment)
            peaks[segment] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        assert peaks[8] < 0.5 * peaks[None], peaks

    def test_best_segment(self):
        assert best_segment(64) == 8
        assert best_segment(12) == 3
        assert best_segment(1) == 1
        assert [best_segment(n) for n in (2, 3, 10)] == [1, 1, 2]
        with pytest.raises(ValueError):
            best_segment(0)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "modes.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "dataclasses", "itertools", "math", "numpy", "typing"}, sorted(modules)
