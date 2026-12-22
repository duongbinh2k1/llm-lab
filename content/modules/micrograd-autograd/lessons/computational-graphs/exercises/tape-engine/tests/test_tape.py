import ast
from pathlib import Path

import numpy as np
import pytest
from tape import (
    Tensor,
    add,
    exp,
    is_grad_enabled,
    mul,
    no_grad,
    saved_nbytes,
    sigmoid,
    sum_all,
)


def rand(seed, shape=(3, 4), requires_grad=False):
    return Tensor(np.random.default_rng(seed).normal(size=shape), requires_grad=requires_grad)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def central_diff(f, x, h=1e-6):
    """d f(x) / dx for a scalar function of an array, by central differences in float64."""
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (f(up) - f(down)) / (2 * h)
    return grad


class TestForwardAndGraph:
    def test_values(self):
        a, b = rand(0), rand(1)
        np.testing.assert_allclose(add(a, b).data, a.data + b.data)
        np.testing.assert_allclose(mul(a, b).data, a.data * b.data)
        np.testing.assert_allclose(exp(a).data, np.exp(a.data))
        np.testing.assert_allclose(sigmoid(a).data, sig(a.data))
        assert sum_all(a).data.shape == ()
        assert sum_all(a).data == pytest.approx(a.data.sum())
        raw = np.ones(3)
        t = Tensor(raw)
        t.data[0] = 5.0
        assert raw[0] == 1.0 and t.data.dtype == np.float64  # the constructor copies

    def test_sigmoid_does_not_overflow(self):
        with np.errstate(over="raise"):
            out = sigmoid(Tensor([-1000.0, 0.0, 1000.0])).data
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0])

    def test_operators(self):
        a, b = rand(0, requires_grad=True), rand(1)
        assert (a + b).grad_fn.name == "AddBackward"
        assert (a * b).grad_fn.name == "MulBackward"

    def test_node_names_and_inputs(self):
        x = rand(0, requires_grad=True)
        y = rand(1)
        out = sum_all(sigmoid(exp(mul(x, y))))
        assert out.grad_fn.name == "SumBackward"
        s = out.grad_fn.inputs[0]
        assert s.grad_fn.name == "SigmoidBackward"
        e = s.grad_fn.inputs[0]
        assert e.grad_fn.name == "ExpBackward"
        m = e.grad_fn.inputs[0]
        assert m.grad_fn.name == "MulBackward"
        assert m.grad_fn.inputs[0] is x and m.grad_fn.inputs[1] is y

    def test_requires_grad_propagates_from_any_input(self):
        a, b = rand(0, requires_grad=True), rand(1)
        assert mul(a, b).requires_grad and mul(b, a).requires_grad
        out = mul(b, b)
        assert not out.requires_grad and out.grad_fn is None and out.is_leaf

    def test_leaf_flags(self):
        x = rand(0, requires_grad=True)
        y = exp(x)
        assert x.is_leaf and not y.is_leaf

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError):
            add(rand(0, (2, 3)), rand(1, (3, 2)))
        with pytest.raises(ValueError):
            mul(rand(0, (2,)), rand(1, (3,)))

    def test_ops_do_not_mutate_inputs(self):
        a, b = rand(0, requires_grad=True), rand(1)
        a0, b0 = a.data.copy(), b.data.copy()
        sum_all(sigmoid(exp(add(mul(a, b), b)))).backward()
        np.testing.assert_array_equal(a.data, a0)
        np.testing.assert_array_equal(b.data, b0)


class TestBackward:
    def test_matches_central_differences(self):
        x0 = np.random.default_rng(3).normal(size=(3, 4))
        w = Tensor(np.random.default_rng(4).normal(size=(3, 4)))

        def f(arr):
            return float(np.sum(sig(np.exp(arr * w.data) * arr) + arr))

        x = Tensor(x0, requires_grad=True)
        sum_all(add(sigmoid(mul(exp(mul(x, w)), x)), x)).backward()
        np.testing.assert_allclose(x.grad, central_diff(f, x0), rtol=1e-6, atol=1e-8)

    def test_grad_has_input_shape_and_dtype(self):
        x = rand(0, (2, 5), requires_grad=True)
        sum_all(exp(x)).backward()
        assert x.grad.shape == (2, 5) and x.grad.dtype == np.float64

    def test_fan_out_accumulates(self):
        x = Tensor([2.0], requires_grad=True)
        y = Tensor([3.0], requires_grad=True)
        f = add(mul(x, y), mul(x, x))
        f.backward()
        assert x.grad[0] == pytest.approx(7.0)
        assert y.grad[0] == pytest.approx(2.0)

    def test_each_node_runs_once(self):
        x = Tensor([1.0], requires_grad=True)
        y = x
        for _ in range(30):
            y = add(y, y)  # 2**30 paths, 31 nodes
        calls = []
        node = y.grad_fn
        while node is not None:
            original = node._backward
            node._backward = lambda g, v, original=original: calls.append(1) or original(g, v)
            node = node.inputs[0].grad_fn
        y.backward()
        assert len(calls) == 30
        assert x.grad[0] == pytest.approx(2.0**30)

    def test_deep_chain_without_recursion(self):
        x = Tensor([0.5], requires_grad=True)
        y = x
        for _ in range(20_000):
            y = add(y, Tensor([0.0]))
        y.backward()
        assert x.grad[0] == 1.0

    def test_leaf_grad_accumulates_across_backward_calls(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        sum_all(mul(x, x)).backward()
        sum_all(mul(x, x)).backward()
        np.testing.assert_allclose(x.grad, [4.0, 8.0])

    def test_non_leaf_grad_only_when_retained(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        a = mul(x, Tensor([3.0, 3.0]))
        b = exp(x)
        a.retain_grad()
        sum_all(mul(a, b)).backward()
        np.testing.assert_allclose(a.grad, np.exp([1.0, 2.0]))
        assert b.grad is None

    def test_retain_grad_on_leaf_is_harmless_and_rejected_without_grad(self):
        x = Tensor([1.0], requires_grad=True)
        x.retain_grad()
        sum_all(exp(x)).backward()
        assert x.grad[0] == pytest.approx(np.e)
        with pytest.raises(RuntimeError):
            Tensor([1.0]).retain_grad()

    def test_inputs_without_grad_get_nothing(self):
        x = Tensor([1.0], requires_grad=True)
        c = Tensor([4.0])
        sum_all(mul(x, c)).backward()
        assert c.grad is None
        assert x.grad[0] == 4.0

    def test_explicit_grad_is_a_vector_jacobian_product(self):
        x = Tensor([0.0, 1.0, -2.0], requires_grad=True)
        y = exp(x)
        u = np.array([1.0, 2.0, 3.0])
        y.backward(u)
        np.testing.assert_allclose(x.grad, u * np.exp(x.data))

    def test_backward_errors(self):
        with pytest.raises(RuntimeError):
            sum_all(Tensor([1.0])).backward()  # does not require grad
        x = Tensor([1.0, 2.0], requires_grad=True)
        with pytest.raises(RuntimeError):
            exp(x).backward()  # not a one-element output
        with pytest.raises(ValueError):
            exp(x).backward(np.ones(3))


class TestSavedValues:
    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            (lambda a, b: add(a, b), 0),
            (lambda a, b: mul(a, b), 2),
            (lambda a, b: exp(a), 1),
            (lambda a, b: sigmoid(a), 1),
            (lambda a, b: sum_all(a), 0),
        ],
    )
    def test_what_each_op_saves(self, op, expected):
        a, b = rand(0, (8, 8), True), rand(1, (8, 8), True)
        assert saved_nbytes(op(a, b)) == expected * 8 * 8 * 8

    def test_mul_saves_only_what_is_needed(self):
        a, b = rand(0, (10,), True), rand(1, (10,))
        node = mul(a, b).grad_fn
        assert [s.tensor for s in node.saved] == [b]
        node = mul(b, a).grad_fn
        assert [s.tensor for s in node.saved] == [b]

    def test_exp_and_sigmoid_save_their_output(self):
        x = rand(0, (4,), True)
        for fn in (exp, sigmoid):
            y = fn(x)
            assert [s.tensor for s in y.grad_fn.saved] == [y]

    def test_shared_buffers_counted_once(self):
        x = rand(0, (16,), True)
        assert saved_nbytes(mul(x, x)) == 16 * 8

    def test_whole_graph_is_counted(self):
        x = rand(0, (100,), True)
        w = rand(1, (100,))
        loss = sum_all(sigmoid(mul(exp(x), w)))  # exp out, w, sigmoid out
        assert saved_nbytes(loss) == 3 * 100 * 8

    def test_backward_releases_saved_values(self):
        x = rand(0, (50,), True)
        loss = sum_all(exp(x))
        assert saved_nbytes(loss) == 400
        loss.backward()
        assert saved_nbytes(loss) == 0

    def test_second_backward_fails_after_release(self):
        x = rand(0, (5,), True)
        loss = sum_all(exp(x))
        loss.backward()
        with pytest.raises(RuntimeError, match="backward through the graph a second time"):
            loss.backward()

    def test_retain_graph_keeps_saved_values(self):
        x = Tensor([0.0, 1.0], requires_grad=True)
        loss = sum_all(exp(x))
        loss.backward(retain_graph=True)
        assert saved_nbytes(loss) == 16
        loss.backward()
        np.testing.assert_allclose(x.grad, 2 * np.exp([0.0, 1.0]))
        assert saved_nbytes(loss) == 0

    def test_running_total_of_losses_keeps_every_graph(self):
        total = Tensor(0.0)
        detached_total = Tensor(0.0)
        for i in range(4):
            x = rand(i, (32,), True)
            loss = sum_all(exp(x))
            total = add(total, loss)
            detached_total = add(detached_total, loss.detach())
        assert saved_nbytes(total) == 4 * 32 * 8
        assert saved_nbytes(detached_total) == 0


class TestNoGradAndDetach:
    def test_no_grad_records_nothing(self):
        x = rand(0, requires_grad=True)
        with no_grad():
            assert not is_grad_enabled()
            y = sigmoid(mul(exp(x), x))
        assert is_grad_enabled()
        assert not y.requires_grad and y.grad_fn is None and saved_nbytes(y) == 0

    def test_no_grad_nests_and_restores_on_exception(self):
        with pytest.raises(KeyError), no_grad():
            with no_grad():
                pass
            assert not is_grad_enabled()
            raise KeyError("boom")
        assert is_grad_enabled()

    def test_detach_shares_buffer_but_leaves_graph(self):
        x = rand(0, (3,), True)
        y = exp(x)
        d = y.detach()
        assert d.data is y.data
        assert not d.requires_grad and d.grad_fn is None and d.is_leaf
        out = mul(d, x)
        out_sum = sum_all(out)
        out_sum.backward()
        np.testing.assert_allclose(x.grad, np.exp(x.data))  # d is a constant: no path through exp


class TestVersionCounters:
    def test_inplace_bumps_version(self):
        t = Tensor([1.0, 2.0])
        assert t.version == 0
        t.add_(1.0)
        t.mul_(Tensor([2.0, 3.0]))
        assert t.version == 2
        np.testing.assert_allclose(t.data, [4.0, 9.0])

    def test_inplace_returns_self_and_checks_shape(self):
        t = Tensor([1.0, 2.0])
        assert t.add_(1.0) is t
        with pytest.raises(ValueError):
            t.mul_(np.ones(3))

    def test_inplace_on_tensor_requiring_grad_rejected_unless_no_grad(self):
        p = Tensor([1.0], requires_grad=True)
        with pytest.raises(RuntimeError):
            p.add_(1.0)
        with pytest.raises(RuntimeError):
            exp(p).mul_(2.0)
        with no_grad():
            p.add_(1.0)
        assert p.data[0] == 2.0 and p.version == 1

    def test_modifying_a_saved_input_breaks_backward(self):
        w = Tensor([1.0, 2.0], requires_grad=True)
        a = Tensor([3.0, 4.0])
        loss = sum_all(mul(a, w))  # a is saved for the gradient of w
        a.add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()

    def test_modifying_an_unsaved_input_is_fine(self):
        w = Tensor([1.0, 2.0], requires_grad=True)
        a = Tensor([3.0, 4.0])
        loss = sum_all(add(a, w))  # add saves nothing
        a.mul_(10.0)
        loss.backward()
        np.testing.assert_allclose(w.grad, [1.0, 1.0])

    def test_detached_view_shares_the_version_counter(self):
        x = Tensor([0.0, 1.0], requires_grad=True)
        y = sigmoid(x)  # saves its output
        y.detach().mul_(2.0)
        assert y.version == 1
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            sum_all(y).backward()

    def test_optimizer_update_between_forward_and_backward_is_caught(self):
        w = Tensor([1.0, 2.0], requires_grad=True)
        x = Tensor([3.0, 4.0], requires_grad=True)
        loss = sum_all(mul(x, w))  # w is saved for the gradient of x
        with no_grad():
            w.add_(-0.1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()

    def test_update_after_backward_then_new_forward_is_fine(self):
        w = Tensor([1.0, 2.0], requires_grad=True)
        x = Tensor([3.0, 4.0])
        for _ in range(3):
            w.grad = None
            loss = sum_all(mul(mul(x, w), w))
            loss.backward()
            with no_grad():
                w.add_(-0.01 * w.grad)
        assert w.version == 3


class TestBuffersAndCopies:
    def test_first_grad_is_a_private_copy(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = Tensor([3.0, 4.0], requires_grad=True)
        sum_all(add(x, y)).backward()  # AddBackward hands the same array to both inputs
        assert not np.shares_memory(x.grad, y.grad)
        np.testing.assert_allclose(x.grad, [1.0, 1.0])

    def test_retained_non_leaf_grad_accumulates(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = exp(x)
        y.retain_grad()
        loss = sum_all(mul(y, Tensor([2.0, 3.0])))
        loss.backward(retain_graph=True)
        loss.backward()
        np.testing.assert_allclose(y.grad, [4.0, 6.0])
        np.testing.assert_allclose(x.grad, 2 * np.array([2.0, 3.0]) * np.exp([1.0, 2.0]))

    def test_inplace_writes_into_the_shared_buffer(self):
        x = Tensor([1.0, 2.0], requires_grad=True)
        y = exp(x)
        buffer = y.data
        d = y.detach()
        d.mul_(2.0)
        assert d.data is buffer and y.data is buffer
        np.testing.assert_allclose(y.data, 2 * np.exp([1.0, 2.0]))

    def test_buffer_saved_by_two_nodes_counted_once(self):
        x = rand(0, (16,), True)
        z = rand(1, (16,), True)
        w = rand(2, (16,))
        assert saved_nbytes(add(mul(x, w), mul(z, w))) == 16 * 8  # only w is saved, by both MulBackward nodes

    def test_inplace_rejects_non_scalar_broadcast(self):
        t = Tensor([1.0, 2.0])
        t.add_(np.array(1.0))  # a 0-d value counts as a scalar
        np.testing.assert_allclose(t.data, [2.0, 3.0])
        with pytest.raises(ValueError):
            t.add_(np.ones(1))
        assert t.version == 1


def test_uses_numpy_only():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "tape.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    assert modules <= {"__future__", "collections", "contextlib", "dataclasses", "numpy", "typing"}, sorted(modules)
