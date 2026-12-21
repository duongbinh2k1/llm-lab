import math

import pytest
from autograd import Value, numerical_grad


def grads_of(f, *xs):
    """Run f on fresh Values, call backward, return (output, [grad of each input])."""
    values = [Value(x) for x in xs]
    out = f(*values)
    out.backward()
    return out, [v.grad for v in values]


def test_product_and_sum_by_hand():
    out, (ga, gb) = grads_of(lambda a, b: a * b + a, 3.0, -2.0)
    assert out.data == pytest.approx(-3.0)
    assert ga == pytest.approx(-1.0), "d(ab + a)/da = b + 1"
    assert gb == pytest.approx(3.0), "d(ab + a)/db = a"


def test_a_value_used_twice_accumulates():
    _, (gx,) = grads_of(lambda x: x * x, 3.0)
    assert gx == pytest.approx(6.0), "x * x uses x twice: both uses add into x.grad (+=, not =)"
    _, (gx,) = grads_of(lambda x: (x + 1) * (x + 1) + (x + 1), 2.0)
    assert gx == pytest.approx(7.0), "y = x + 1 feeds two places; d/dx (y² + y) = 2y + 1 = 7"


@pytest.mark.parametrize(
    ("name", "f", "plain"),
    [
        ("exp", lambda x: x.exp() + x.exp(), lambda x: 2 * math.exp(x)),
        ("log", lambda x: x.log() + x.log(), lambda x: 2 * math.log(x)),
        ("tanh", lambda x: x.tanh() + x.tanh(), lambda x: 2 * math.tanh(x)),
        ("relu", lambda x: x.relu() + x.relu(), lambda x: 2 * max(x, 0.0)),
        ("pow", lambda x: x**2 + x**3, lambda x: x**2 + x**3),
    ],
)
def test_every_operation_accumulates_into_its_input(name, f, plain):
    _, (gx,) = grads_of(f, 0.8)
    assert gx == pytest.approx(numerical_grad(plain, [0.8])[0], rel=1e-6), (
        f"{name}: an input used by two operations gets gradient from both (+=, not =)"
    )


def test_a_shared_unary_result_accumulates():
    def f(x):
        t = x.tanh()
        return t * t

    _, (gx,) = grads_of(f, 0.5)
    assert gx == pytest.approx(2 * math.tanh(0.5) * (1 - math.tanh(0.5) ** 2))


@pytest.mark.parametrize(
    ("name", "f", "plain", "xs"),
    [
        ("pow", lambda x: x**3, lambda x: x**3, [1.5]),
        ("negative pow", lambda x: x**-2, lambda x: x**-2, [0.7]),
        ("exp", lambda x: x.exp(), math.exp, [0.3]),
        ("log", lambda x: x.log(), math.log, [2.5]),
        ("tanh", lambda x: x.tanh(), math.tanh, [0.4]),
        ("division", lambda a, b: a / b, lambda a, b: a / b, [1.2, -0.8]),
        ("subtraction", lambda a, b: 2 - a - b * 3, lambda a, b: 2 - a - b * 3, [0.5, 1.5]),
        ("rtruediv", lambda x: 1 / (1 + (-x).exp()), lambda x: 1 / (1 + math.exp(-x)), [0.9]),
        (
            "neuron",
            lambda w1, w2, b, x1, x2: (w1 * x1 + w2 * x2 + b).tanh(),
            lambda w1, w2, b, x1, x2: math.tanh(w1 * x1 + w2 * x2 + b),
            [0.3, -1.1, 0.2, 2.0, 0.5],
        ),
        (
            "softplus",
            lambda x: (1 + x.exp()).log(),
            lambda x: math.log(1 + math.exp(x)),
            [-0.6],
        ),
        # Each operation below feeds another one, so its backward must multiply by out.grad.
        ("log in a chain", lambda x: (x.log() * 3).tanh() * 2, lambda x: math.tanh(math.log(x) * 3) * 2, [1.3]),
        ("tanh in a chain", lambda x: x.tanh() ** 2 * 3, lambda x: math.tanh(x) ** 2 * 3, [0.7]),
        ("relu in a chain", lambda x: (x * 2).relu() * x * 3, lambda x: max(2 * x, 0.0) * x * 3, [0.9]),
    ],
)
def test_matches_numerical_gradient(name, f, plain, xs):
    out, got = grads_of(f, *xs)
    assert out.data == pytest.approx(plain(*xs)), f"{name}: wrong forward value"
    expected = numerical_grad(plain, xs)
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-9), (
        f"{name}: gradient {got} vs finite differences {expected}"
    )


def test_relu_passes_gradient_only_where_positive():
    _, (gp,) = grads_of(lambda x: (x * 2).relu(), 1.5)
    _, (gn,) = grads_of(lambda x: (x * 2).relu(), -1.5)
    _, (gz,) = grads_of(lambda x: (x * 2).relu(), 0.0)
    assert (gp, gn, gz) == (2.0, 0.0, 0.0), (
        f"relu'(z) is 1 for z > 0 and 0 for z <= 0 (0 at exactly 0, like PyTorch), got {(gp, gn, gz)}"
    )


def test_constants_mix_with_values():
    out, (gx,) = grads_of(lambda x: 3 * x + 1 - x / 2, 4.0)
    assert out.data == pytest.approx(11.0)
    assert gx == pytest.approx(2.5)


def all_nodes(root):
    seen, stack = {}, [root]
    while stack:
        node = stack.pop()
        if id(node) not in seen:
            seen[id(node)] = node
            stack.extend(node._parents)
    return list(seen.values())


def test_each_node_is_visited_once():
    """x doubled 12 times: 4096 paths from output to input, but only 13 nodes."""
    x = Value(1.0)
    y = x
    for _ in range(12):
        y = y + y
    calls = {}
    for node in all_nodes(y):
        original = node._backward

        def counted(node=node, original=original):
            calls[id(node)] = calls.get(id(node), 0) + 1
            original()

        node._backward = counted
    y.backward()
    assert max(calls.values()) == 1, (
        f"a node's _backward ran {max(calls.values())} times: order the graph once (topological order), "
        "do not walk it once per path"
    )
    assert len(calls) == 13, "every node's _backward runs once"
    assert x.grad == 2.0**12


def test_deep_graph_does_not_hit_the_recursion_limit():
    x = Value(0.5)
    y = x
    for _ in range(20_000):
        y = y * 1.0 + 0.0
    y.backward()  # a recursive depth-first search fails here with RecursionError
    assert x.grad == pytest.approx(1.0)


def test_backward_does_not_change_data():
    a, b = Value(2.0), Value(3.0)
    out = (a * b).tanh()
    before = (a.data, b.data, out.data)
    out.backward()
    assert (a.data, b.data, out.data) == before


def test_numerical_grad_is_central_and_per_argument():
    got = numerical_grad(lambda x, y: math.exp(x) * y, [1.0, 2.0])
    assert len(got) == 2
    assert got[0] == pytest.approx(2 * math.e, rel=1e-9), (
        "with h = 1e-5 a central difference is accurate to ~1e-10; a forward difference is off by ~1e-5"
    )
    assert got[1] == pytest.approx(math.e, rel=1e-9)
