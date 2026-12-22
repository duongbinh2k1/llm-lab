import ast
from pathlib import Path

import numpy as np
import pytest
from tensor import (
    PARAM_NAMES,
    Context,
    Function,
    SiLU,
    Tensor,
    cross_entropy,
    embedding,
    exp,
    gather_last,
    log,
    log_softmax,
    matmul,
    model_loss,
    relu,
    reshape,
    silu,
    train,
    unbroadcast,
)

# Precomputed with torch 2.16 (float64): F.embedding -> mean(dim=1) -> F.silu(x @ w1 + b1) @ w2 + b2 ->
# F.cross_entropy, trained by torch.optim.SGD(lr=0.5) for 30 steps on make_problem().
TORCH_LOSSES = [
    1.5207526867215944, 1.3452174805487926, 1.3042213197399533, 1.2836461889673616, 1.2694026323756697,
    1.2576085447504892, 1.2469048189292244, 1.2367204951784008, 1.2267760878838627, 1.2169167210505087,
    1.207048029463932, 1.1971085981222995, 1.1870569226522925, 1.1768647373160555, 1.166513391956426,
    1.1559917985050332, 1.1452952263839453, 1.1344245646333826, 1.1233858308117004, 1.1121897895762212,
    1.1008515893159612, 1.0893903531302078, 1.0778286809232978, 1.0661920375946392, 1.0545080205347142,
    1.0428055182374876, 1.0311137897778933, 1.0194615102827134, 1.007875838140255, 0.9963815636478627,
]  # fmt: skip
TORCH_GRAD_NORMS = {
    "emb": 0.089139652909636,
    "w1": 0.28086363496999744,
    "b1": 0.21517496819762874,
    "w2": 0.5242218253529959,
    "b2": 0.3214975305837432,
}
TORCH_EMB_GRAD_ROW_SUMS = [
    0.00045369666641760596, 0.004797155356932805, 0.012025204408512211, 0.007032933674898909,
    0.006453266595538688, 0.008210776651273914, 0.003219178829654658, 0.003915816808319187,
    0.0172569917634325, -0.00276370338958355, -0.0013226756799855494, -0.006865969003398534,
]  # fmt: skip


def make_problem(seed=2024, V=12, T=5, d=8, H=16, C=4, B=24):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, V, size=(B, T))
    targets = rng.integers(0, C, size=B)
    params = {
        "emb": rng.normal(size=(V, d)),
        "w1": rng.normal(size=(d, H)) / np.sqrt(d),
        "b1": np.zeros(H),
        "w2": rng.normal(size=(H, C)) / np.sqrt(H),
        "b2": np.zeros(C),
    }
    return params, ids, targets


def arr(seed, shape):
    return np.random.default_rng(seed).normal(size=shape)


def check_grads(fn, arrays, rtol=1e-6, atol=1e-8, h=1e-6):
    """Backprop fn(*tensors).sum() and compare every input gradient with central differences."""
    tensors = [Tensor(a, requires_grad=True) for a in arrays]
    fn(*tensors).sum().backward()
    for k, t in enumerate(tensors):
        num = np.zeros_like(arrays[k])
        for i in np.ndindex(arrays[k].shape):
            up = [a.copy() for a in arrays]
            down = [a.copy() for a in arrays]
            up[k][i] += h
            down[k][i] -= h
            f_up = fn(*[Tensor(a) for a in up]).data.sum()
            f_down = fn(*[Tensor(a) for a in down]).data.sum()
            num[i] = (f_up - f_down) / (2 * h)
        assert t.grad is not None and t.grad.shape == arrays[k].shape
        np.testing.assert_allclose(t.grad, num, rtol=rtol, atol=atol)


class TestUnbroadcast:
    def test_sums_leading_axes(self):
        g = np.ones((2, 3, 4))
        np.testing.assert_array_equal(unbroadcast(g, (4,)), np.full(4, 6.0))

    def test_sums_size_one_axes_with_keepdims(self):
        g = arr(0, (2, 3, 4))
        np.testing.assert_allclose(unbroadcast(g, (3, 1)), g.sum(axis=(0, 2))[:, None])
        np.testing.assert_allclose(unbroadcast(g, (2, 1, 4)), g.sum(axis=1, keepdims=True))

    def test_identity_and_scalar(self):
        g = arr(1, (3, 2))
        np.testing.assert_array_equal(unbroadcast(g, (3, 2)), g)
        assert unbroadcast(g, ()).shape == ()
        assert unbroadcast(g, ()) == pytest.approx(g.sum())

    def test_rejects_incompatible_shape(self):
        with pytest.raises(ValueError):
            unbroadcast(np.ones((2, 3)), (2,))


class TestElementwiseAndBroadcast:
    @pytest.mark.parametrize(("sa", "sb"), [((3, 4), (4,)), ((2, 3, 4), (3, 1)), ((1, 4), (3, 1)), ((), (2, 2))])
    def test_add_mul_sub_grads(self, sa, sb):
        a, b = arr(1, sa), arr(2, sb)
        check_grads(lambda x, y: x + y, [a, b])
        check_grads(lambda x, y: x * y, [a, b])
        check_grads(lambda x, y: x - y * 2.0, [a, b])

    def test_scalar_operands_and_neg(self):
        a = arr(3, (2, 3))
        check_grads(lambda x: 3.0 * x + 1.0 - x * 0.5, [a])
        check_grads(lambda x: -x, [a])
        t = Tensor(a)
        np.testing.assert_allclose((2.0 + t).data, a + 2.0)

    def test_unary_ops(self):
        a = arr(4, (3, 3))
        check_grads(exp, [a])
        check_grads(lambda x: log(exp(x) + 1.0), [a])
        check_grads(relu, [a + 0.05])  # away from the kink

    def test_relu_derivative_at_zero_is_zero(self):
        x = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
        relu(x).sum().backward()
        np.testing.assert_array_equal(x.grad, [0.0, 0.0, 1.0])


class TestMatmulAndReductions:
    @pytest.mark.parametrize(("sa", "sb"), [((2, 3, 4), (4, 5)), ((2, 3, 4), (2, 4, 2))])
    def test_matmul_grads(self, sa, sb):
        check_grads(matmul, [arr(5, sa), arr(6, sb)])

    def test_matmul_broadcast_batch(self):
        check_grads(lambda x, y: x @ y, [arr(7, (1, 3, 4)), arr(8, (2, 1, 4, 2))])

    def test_matmul_rejects_vectors(self):
        with pytest.raises(ValueError):
            matmul(Tensor(np.ones(3)), Tensor(np.ones((3, 2))))

    @pytest.mark.parametrize(("axis", "keepdims"), [(None, False), ((0, 2), False), (-1, True)])
    def test_sum_and_mean(self, axis, keepdims):
        a = arr(9, (2, 3, 4))
        out = Tensor(a).sum(axis=axis, keepdims=keepdims)
        np.testing.assert_allclose(out.data, a.sum(axis=axis, keepdims=keepdims))
        np.testing.assert_allclose(
            Tensor(a).mean(axis=axis, keepdims=keepdims).data, a.mean(axis=axis, keepdims=keepdims)
        )
        check_grads(lambda x: x.sum(axis=axis, keepdims=keepdims) * x.sum(axis=axis, keepdims=keepdims), [a])
        check_grads(lambda x: x.mean(axis=axis, keepdims=keepdims), [a])

    def test_reshape(self):
        check_grads(lambda x: reshape(x, (3, 4)) @ Tensor(arr(11, (4, 2))), [arr(10, (2, 6))])


class TestBackwardMechanics:
    def test_fan_out_and_each_node_once(self):
        x = Tensor(np.array([1.5]), requires_grad=True)
        y = x
        for _ in range(25):
            y = y + y
        y.sum().backward()
        assert x.grad[0] == pytest.approx(2.0**25)

    def test_needs_scalar_output(self):
        with pytest.raises(ValueError):
            Tensor(np.ones(3), requires_grad=True).backward()

    def test_constants_get_no_grad(self):
        w = Tensor(arr(12, (3, 2)), requires_grad=True)
        x = Tensor(arr(13, (4, 3)))
        (x @ w).sum().backward()
        assert x.grad is None and w.grad is not None
        assert not (x * 2.0).requires_grad

    def test_grads_accumulate_across_backward_calls(self):
        x = Tensor(arr(30, (2, 3)), requires_grad=True)
        (x * x).sum().backward()
        (x * x).sum().backward()
        np.testing.assert_allclose(x.grad, 4 * x.data)

    def test_intermediate_tensors_get_grad(self):
        x = Tensor(arr(31, (2, 3)), requires_grad=True)
        y = exp(x)
        (y * 3.0).sum().backward()
        np.testing.assert_allclose(y.grad, np.full((2, 3), 3.0))
        np.testing.assert_allclose(x.grad, 3.0 * np.exp(x.data))

    def test_first_grad_is_a_private_copy(self):
        a = Tensor(np.ones(3), requires_grad=True)
        b = Tensor(np.ones(3), requires_grad=True)
        (a + b).sum().backward()  # add hands the same gradient array to both inputs
        assert not np.shares_memory(a.grad, b.grad)
        np.testing.assert_allclose(a.grad, np.ones(3))

    def test_backward_rejects_gradient_of_wrong_shape(self):
        class WrongShape(Function):
            @staticmethod
            def forward(ctx, a):
                return a.sum(axis=0)

            @staticmethod
            def backward(ctx, grad):
                return (grad,)  # should be broadcast back to (2, 3)

        Tensor([2.0], requires_grad=True).sum().backward()  # positive control: a working backward()
        out = WrongShape.apply(Tensor(np.ones((2, 3)), requires_grad=True))
        with pytest.raises(RuntimeError):
            out.sum().backward()

    def test_does_not_mutate_inputs(self):
        params, ids, targets = make_problem()
        copies = {k: v.copy() for k, v in params.items()}
        ids0, t0 = ids.copy(), targets.copy()
        train(params, ids, targets, lr=0.5, steps=2)
        for k in params:
            np.testing.assert_array_equal(params[k], copies[k])
        np.testing.assert_array_equal(ids, ids0)
        np.testing.assert_array_equal(targets, t0)


class TestGatherScatter:
    def test_embedding_forward(self):
        w = arr(14, (5, 3))
        ids = np.array([[0, 4], [4, 4]])
        out = embedding(Tensor(w), ids)
        assert out.shape == (2, 2, 3)
        np.testing.assert_array_equal(out.data, w[ids])

    def test_embedding_repeated_ids_accumulate(self):
        w = Tensor(arr(15, (5, 3)), requires_grad=True)
        ids = np.array([1, 3, 1, 1])
        g = arr(16, (4, 3))
        (embedding(w, ids) * Tensor(g)).sum().backward()
        want = np.zeros((5, 3))
        want[1] = g[0] + g[2] + g[3]
        want[3] = g[1]
        np.testing.assert_allclose(w.grad, want)

    def test_embedding_matches_finite_differences(self):
        ids = np.array([[0, 2, 2], [1, 2, 0]])
        check_grads(lambda w: embedding(w, ids) * embedding(w, ids), [arr(17, (4, 2))])

    def test_embedding_rejects_bad_ids(self):
        w = Tensor(np.ones((4, 2)))
        for bad in (np.array([4]), np.array([-1]), np.array([0.0, 1.0])):
            with pytest.raises(ValueError):
                embedding(w, bad)

    def test_gather_last(self):
        a = arr(18, (2, 3, 5))
        idx = np.array([[[0, 4], [2, 2], [1, 3]], [[4, 4], [0, 1], [3, 0]]])
        np.testing.assert_array_equal(gather_last(Tensor(a), idx).data, np.take_along_axis(a, idx, axis=-1))
        check_grads(lambda x: gather_last(x, idx) * gather_last(x, idx), [a])

    def test_gather_rejects_bad_index(self):
        a = Tensor(np.ones((2, 3)))
        with pytest.raises(ValueError):
            gather_last(a, np.array([[0], [3]]))
        with pytest.raises(ValueError):
            gather_last(a, np.array([[0], [1], [2]]))


class TestLogSoftmaxAndCrossEntropy:
    def test_log_softmax_values_and_stability(self):
        z = np.array([[1000.0, 1001.0, 999.0], [-1000.0, 0.0, 1000.0]])
        out = log_softmax(Tensor(z)).data
        assert np.isfinite(out).all()
        np.testing.assert_allclose(np.exp(out).sum(axis=-1), [1.0, 1.0])
        np.testing.assert_allclose(out[0], np.array([1.0, 2.0, 0.0]) - 2.0 - np.log(np.exp([-1.0, 0.0, -2.0]).sum()))

    def test_log_softmax_grads(self):
        weights = arr(20, (3, 4))
        check_grads(lambda x: log_softmax(x) * Tensor(weights), [arr(19, (3, 4))])

    def test_log_softmax_is_one_fused_node(self):
        x = Tensor(arr(21, (2, 4)), requires_grad=True)
        out = log_softmax(x)
        assert out._parents == (x,)

    def test_log_softmax_backward_at_extreme_logits(self):
        x = Tensor(np.array([[-1000.0, 0.0, 1000.0]]), requires_grad=True)
        gather_last(log_softmax(x), np.array([[0]])).sum().backward()
        np.testing.assert_allclose(x.grad, [[1.0, 0.0, -1.0]], atol=1e-12)

    def test_cross_entropy_gradient_is_softmax_minus_onehot(self):
        z = arr(22, (5, 4))
        y = np.array([0, 3, 3, 1, 2])
        logits = Tensor(z, requires_grad=True)
        loss = cross_entropy(logits, y)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        assert float(loss.data) == pytest.approx(-np.mean(np.log(p[np.arange(5), y])))
        loss.backward()
        np.testing.assert_allclose(logits.grad, (p - np.eye(4)[y]) / 5, atol=1e-12)

    def test_cross_entropy_rejects_bad_shapes(self):
        with pytest.raises(ValueError):
            cross_entropy(Tensor(np.ones((3, 4))), np.array([0, 1]))
        with pytest.raises(ValueError):
            cross_entropy(Tensor(np.ones((3, 4))), np.array([0, 1, 4]))


class TestCustomFunction:
    def test_silu_values_and_grads(self):
        x = np.linspace(-6, 6, 13).reshape(1, 13)
        np.testing.assert_allclose(silu(Tensor(x)).data, x / (1 + np.exp(-x)))
        check_grads(silu, [x])

    def test_silu_no_overflow(self):
        with np.errstate(over="raise"):
            out = silu(Tensor([-1000.0, 1000.0])).data
        np.testing.assert_allclose(out, [0.0, 1000.0], atol=1e-12)

    def test_silu_saves_input_and_sigmoid(self):
        ctx = Context()
        x = np.array([0.0, 2.0])
        SiLU.forward(ctx, x)
        np.testing.assert_allclose(ctx.saved[0], x)
        np.testing.assert_allclose(ctx.saved[1], 1 / (1 + np.exp(-x)))

    def test_apply_with_two_inputs(self):
        class Hypot(Function):
            @staticmethod
            def forward(ctx, a, b):
                out = np.sqrt(a * a + b * b)
                ctx.save_for_backward(a, b, out)
                return out

            @staticmethod
            def backward(ctx, grad):
                a, b, out = ctx.saved
                return grad * a / out, grad * b / out

        check_grads(Hypot.apply, [arr(23, (3,)) + 3.0, arr(24, (3,))])
        c = Hypot.apply(Tensor([3.0]), Tensor([4.0], requires_grad=True))
        assert c.requires_grad and c.data[0] == 5.0

    def test_apply_with_none_gradient_and_constant_input(self):
        class Scale(Function):
            @staticmethod
            def forward(ctx, a, s):
                ctx.save_for_backward(s)
                return a * s

            @staticmethod
            def backward(ctx, grad):
                (s,) = ctx.saved
                return grad * s, None

        a = Tensor(np.ones(3), requires_grad=True)
        Scale.apply(a, np.array([1.0, 2.0, 3.0])).sum().backward()
        np.testing.assert_allclose(a.grad, [1.0, 2.0, 3.0])

    def test_apply_checks_gradient_count(self):
        class Bad(Function):
            @staticmethod
            def forward(ctx, a, b):
                return a + b

            @staticmethod
            def backward(ctx, grad):
                return (grad,)

        Tensor([2.0], requires_grad=True).sum().backward()  # positive control: a working backward()
        out = Bad.apply(Tensor([1.0], requires_grad=True), Tensor([2.0], requires_grad=True))
        with pytest.raises(RuntimeError):
            out.sum().backward()


class TestAgainstTorch:
    def test_first_step_gradients(self):
        params, ids, targets = make_problem()
        tensors = {k: Tensor(v, requires_grad=True) for k, v in params.items()}
        loss = model_loss(tensors, ids, targets)
        assert float(loss.data) == pytest.approx(TORCH_LOSSES[0], rel=1e-12)
        loss.backward()
        for k in PARAM_NAMES:
            assert np.linalg.norm(tensors[k].grad) == pytest.approx(TORCH_GRAD_NORMS[k], rel=1e-10)
        np.testing.assert_allclose(tensors["emb"].grad.sum(axis=1), TORCH_EMB_GRAD_ROW_SUMS, rtol=1e-9, atol=1e-15)

    def test_training_matches_torch_sgd(self):
        params, ids, targets = make_problem()
        losses = train(params, ids, targets, lr=0.5, steps=30)
        assert len(losses) == 30 and all(isinstance(v, float) for v in losses)
        np.testing.assert_allclose(losses, TORCH_LOSSES, rtol=1e-10)

    def test_more_argument_errors(self):
        with pytest.raises(ValueError):
            matmul(Tensor(np.ones((2, 3))), Tensor(np.ones(3)))
        with pytest.raises(ValueError):
            embedding(Tensor(np.ones(4)), np.array([0, 1]))
        with pytest.raises(ValueError):
            gather_last(Tensor(np.ones((2, 3))), np.array([[0], [-1]]))
        with pytest.raises(ValueError):
            gather_last(Tensor(np.ones((2, 3))), np.array([[0.0], [1.0]]))
        with pytest.raises(ValueError):
            cross_entropy(Tensor(np.ones((2, 3, 4))), np.array([0, 1]))
        params, ids, targets = make_problem()
        with pytest.raises(ValueError):
            train({**params, "extra": np.ones(2)}, ids, targets, 0.5, 3)

    def test_train_rejects_bad_arguments(self):
        params, ids, targets = make_problem()
        with pytest.raises(ValueError):
            train({k: v for k, v in params.items() if k != "b2"}, ids, targets, 0.5, 3)
        with pytest.raises(ValueError):
            train(params, ids, targets, 0.0, 3)
        with pytest.raises(ValueError):
            train(params, ids, targets, 0.5, 0)


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "tensor.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "collections", "dataclasses", "math", "numpy", "typing"}, sorted(modules)
