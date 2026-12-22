import math

import pytest
import torch
import torch.nn.functional as F
from moe import (
    Expert,
    MoELayer,
    Routing,
    capacity_mask,
    expert_capacity,
    load_balancing_loss,
    route,
    router_z_loss,
    update_expert_bias,
)

torch.set_num_threads(1)


def logits_for(t=40, e=8, seed=0, scale=1.5):
    return torch.randn(t, e, generator=torch.Generator().manual_seed(seed), dtype=torch.float64) * scale


def make_layer(seed=0, **kw):
    args = {"d_model": 12, "d_ff": 20, "n_experts": 6, "top_k": 2}
    args.update(kw)
    torch.manual_seed(seed)
    layer = MoELayer(**args).double()
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0.0, 0.5)
    return layer


def inputs(shape=(3, 7, 12), seed=1):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


# ---------------------------------------------------------------- independent references
def ref_route(z, k, gating, normalize=True, bias=None, scaling=1.0):
    """Token by token with Python lists: sort (-score, expert) and take k."""
    weights, indices = [], []
    for row in z.tolist():
        e = len(row)
        if gating == "softmax_topk":
            m = max(row)
            ex = [math.exp(v - m) for v in row]
            p = [v / sum(ex) for v in ex]
            chosen = sorted(range(e), key=lambda i: (-p[i], i))[:k]
            w = [p[i] for i in chosen]
        elif gating == "topk_softmax":
            chosen = sorted(range(e), key=lambda i: (-row[i], i))[:k]
            m = max(row[i] for i in chosen)
            ex = [math.exp(row[i] - m) for i in chosen]
            w = [v / sum(ex) for v in ex]
        else:
            s = [1 / (1 + math.exp(-v)) for v in row]
            b = [0.0] * e if bias is None else bias.tolist()
            chosen = sorted(range(e), key=lambda i: (-(s[i] + b[i]), i))[:k]
            w = [s[i] for i in chosen]
        if normalize and gating != "topk_softmax":
            w = [v / sum(w) for v in w]
        weights.append([v * scaling for v in w])
        indices.append(chosen)
    return torch.tensor(weights, dtype=torch.float64), torch.tensor(indices)


def ref_kept(indices, weights, n_experts, capacity, priority):
    t, k = indices.shape
    load = [0] * n_experts
    kept = [[False] * k for _ in range(t)]
    for slot in range(k):
        order = range(t)
        if priority == "score":
            order = sorted(range(t), key=lambda i: (-float(weights[i, slot]), i))
        for i in order:
            e = int(indices[i, slot])
            if load[e] < capacity:
                load[e] += 1
                kept[i][slot] = True
    return torch.tensor(kept)


def ref_layer_output(layer, x, kept=None):
    """Per-token loop over the layer's own parameters."""
    tokens = x.reshape(-1, x.shape[-1])
    logits = tokens @ layer.router.weight.T
    bias = layer.expert_bias if layer.gating == "sigmoid" else None
    w, idx = ref_route(logits, layer.top_k, layer.gating, layer.normalize, bias, layer.scaling)
    rows = []
    for t in range(tokens.shape[0]):
        y = torch.zeros(tokens.shape[1], dtype=tokens.dtype)
        for j in range(layer.top_k):
            if kept is not None and not kept[t, j]:
                continue
            ex = layer.experts[int(idx[t, j])]
            h = F.silu(ex.gate_proj.weight @ tokens[t]) * (ex.up_proj.weight @ tokens[t])
            y = y + w[t, j] * (ex.down_proj.weight @ h)
        for sh in layer.shared:
            h = F.silu(sh.gate_proj.weight @ tokens[t]) * (sh.up_proj.weight @ tokens[t])
            y = y + sh.down_proj.weight @ h
        rows.append(y)
    return torch.stack(rows).reshape(x.shape)


# ---------------------------------------------------------------- route
@pytest.mark.parametrize("gating", ["softmax_topk", "topk_softmax", "sigmoid"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_route_matches_reference(gating, k):
    z = logits_for(seed=k)
    r = route(z, k, gating)
    w, idx = ref_route(z, k, gating)
    assert isinstance(r, Routing)
    assert r.indices.dtype == torch.int64 and r.indices.shape == (40, k)
    assert torch.equal(r.indices, idx)
    torch.testing.assert_close(r.weights, w, rtol=1e-12, atol=1e-14)


def test_route_without_normalisation_is_qwen_style():
    z = logits_for(seed=3)
    r = route(z, 4, "softmax_topk", normalize=False)
    w, idx = ref_route(z, 4, "softmax_topk", normalize=False)
    assert torch.equal(r.indices, idx)
    torch.testing.assert_close(r.weights, w, rtol=1e-12, atol=1e-14)
    assert bool((r.weights.sum(-1) < 1).all())


def test_softmax_then_topk_renormalised_equals_topk_then_softmax():
    z = logits_for(t=200, seed=4)
    a, b = route(z, 2, "softmax_topk"), route(z, 2, "topk_softmax")
    assert torch.equal(a.indices, b.indices)
    torch.testing.assert_close(a.weights, b.weights, rtol=1e-12, atol=1e-14)


def test_top1_renormalised_weight_is_one():
    r = route(logits_for(seed=5), 1, "softmax_topk")
    torch.testing.assert_close(r.weights, torch.ones(40, 1, dtype=torch.float64))


def test_sigmoid_bias_changes_choice_not_weights():
    z = logits_for(seed=6)
    bias = torch.linspace(-0.5, 0.5, 8, dtype=torch.float64)
    r = route(z, 2, "sigmoid", bias=bias, scaling=2.5)
    w, idx = ref_route(z, 2, "sigmoid", bias=bias, scaling=2.5)
    assert torch.equal(r.indices, idx)
    torch.testing.assert_close(r.weights, w, rtol=1e-12, atol=1e-14)
    s = torch.sigmoid(z).gather(1, r.indices)  # weights come from unbiased scores
    torch.testing.assert_close(r.weights, 2.5 * s / s.sum(-1, keepdim=True), rtol=1e-12, atol=1e-14)
    assert not torch.equal(r.indices, route(z, 2, "sigmoid").indices)


def test_large_bias_forces_expert():
    z = logits_for(seed=7)
    bias = torch.zeros(8, dtype=torch.float64)
    bias[5] = 10.0
    r = route(z, 2, "sigmoid", bias=bias)
    assert bool((r.indices[:, 0] == 5).all())


def test_ties_go_to_smaller_expert_index():
    z = torch.tensor([[1.0, 3.0, 3.0, 3.0, 0.0], [2.0, 2.0, 2.0, 2.0, 2.0]], dtype=torch.float64)
    for gating in ("softmax_topk", "topk_softmax", "sigmoid"):
        r = route(z, 2, gating)
        assert r.indices.tolist() == [[1, 2], [0, 1]], gating


def test_route_float32_input_computes_in_float32():
    z = logits_for(seed=8).float()
    r = route(z, 2)
    assert r.weights.dtype == torch.float32


def test_route_does_not_mutate_inputs():
    z = logits_for(seed=9)
    bias = torch.linspace(-0.1, 0.1, 8, dtype=torch.float64)
    z0, b0 = z.clone(), bias.clone()
    route(z, 3, "sigmoid", bias=bias, scaling=2.0)
    route(z, 3, "softmax_topk")
    assert torch.equal(z, z0) and torch.equal(bias, b0)


def test_route_gradient_reaches_logits():
    z = logits_for(seed=10).requires_grad_(True)
    r = route(z, 2, "softmax_topk", normalize=False)
    r.weights.sum().backward()
    assert z.grad is not None and float(z.grad.abs().sum()) > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0},
        {"k": 9},
        {"k": 2, "gating": "noisy"},
        {"k": 2, "gating": "softmax_topk", "bias": torch.zeros(8, dtype=torch.float64)},
        {"k": 2, "gating": "sigmoid", "bias": torch.zeros(7, dtype=torch.float64)},
        {"k": 2, "gating": "topk_softmax", "normalize": False},
        {"k": 2, "scaling": 0.0},
    ],
)
def test_route_errors(kwargs):
    with pytest.raises(ValueError):
        route(logits_for(), **kwargs)


def test_route_rejects_bad_shape():
    with pytest.raises(ValueError):
        route(torch.zeros(2, 3, 4), 1)


# ---------------------------------------------------------------- capacity
def test_expert_capacity_values():
    assert expert_capacity(64, 8, 2, 1.0) == 16
    assert expert_capacity(64, 8, 2, 1.25) == 20
    assert expert_capacity(10, 4, 1, 1.0) == 3
    assert expert_capacity(7, 8, 2, 2.0) == 4
    assert expert_capacity(1, 64, 1, 1.0) == 1


@pytest.mark.parametrize("args", [(0, 8, 2, 1.0), (8, 0, 1, 1.0), (8, 4, 5, 1.0), (8, 4, 0, 1.0), (8, 4, 2, 0.0)])
def test_expert_capacity_errors(args):
    with pytest.raises(ValueError):
        expert_capacity(*args)


def test_capacity_mask_worked_example_position():
    # 4 tokens, 2 experts, capacity 2: first choices are 0, 0, 0, 1; second choices 1, 1, 1, 0
    idx = torch.tensor([[0, 1], [0, 1], [0, 1], [1, 0]])
    w = torch.tensor([[0.6, 0.4], [0.9, 0.1], [0.7, 0.3], [0.8, 0.2]], dtype=torch.float64)
    kept = capacity_mask(idx, w, 2, 2, "position")
    assert kept.dtype == torch.bool
    assert kept.tolist() == [[True, True], [True, False], [False, False], [True, False]]


def test_capacity_mask_worked_example_score():
    idx = torch.tensor([[0, 1], [0, 1], [0, 1], [1, 0]])
    w = torch.tensor([[0.6, 0.4], [0.9, 0.1], [0.7, 0.3], [0.8, 0.2]], dtype=torch.float64)
    kept = capacity_mask(idx, w, 2, 2, "score")
    assert kept.tolist() == [[False, True], [True, False], [True, False], [True, False]]


@pytest.mark.parametrize("priority", ["position", "score"])
@pytest.mark.parametrize("capacity", [0, 3, 7, 12, 100])
def test_capacity_mask_matches_reference(priority, capacity):
    r = route(logits_for(t=50, seed=11), 2)
    kept = capacity_mask(r.indices, r.weights, 8, capacity, priority)
    assert torch.equal(kept, ref_kept(r.indices, r.weights, 8, capacity, priority))
    loads = torch.bincount(r.indices[kept], minlength=8)
    assert int(loads.max()) <= capacity


def test_score_priority_ties_go_to_smaller_token_index():
    idx = torch.tensor([[0], [0], [0], [0]])
    w = torch.tensor([[0.3], [0.5], [0.5], [0.2]], dtype=torch.float64)
    assert capacity_mask(idx, w, 1, 2, "score").tolist() == [[False], [True], [True], [False]]
    assert capacity_mask(idx, w, 1, 1, "score").tolist() == [[False], [True], [False], [False]]


def test_score_priority_is_rank_by_rank_not_global():
    # unnormalised gates: token 0's second choice (0.8) outweighs token 1's first choice (0.5)
    idx = torch.tensor([[0, 1], [1, 0]])
    w = torch.tensor([[0.9, 0.8], [0.5, 0.1]], dtype=torch.float64)
    assert capacity_mask(idx, w, 2, 1, "score").tolist() == [[True, False], [True, False]]


def test_first_choices_have_priority_over_second():
    # token 0's second choice comes before token 1's first choice in position order only if ranks were ignored
    idx = torch.tensor([[1, 0], [0, 1]])
    w = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float64)
    assert capacity_mask(idx, w, 2, 1).tolist() == [[True, False], [True, False]]


def test_capacity_mask_does_not_mutate_and_errors():
    idx = torch.tensor([[0, 1], [2, 0]])
    w = torch.tensor([[0.5, 0.5], [0.7, 0.3]], dtype=torch.float64)
    i0, w0 = idx.clone(), w.clone()
    capacity_mask(idx, w, 3, 1, "score")
    assert torch.equal(idx, i0) and torch.equal(w, w0)
    with pytest.raises(ValueError):
        capacity_mask(idx, w, 2, 1)  # expert 2 out of range
    with pytest.raises(ValueError):
        capacity_mask(idx, w[:, :1], 3, 1)
    with pytest.raises(ValueError):
        capacity_mask(idx, w, 3, -1)
    with pytest.raises(ValueError):
        capacity_mask(idx, w, 3, 1, "random")


# ---------------------------------------------------------------- the layer
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"top_k": 1},
        {"top_k": 3, "normalize": False},
        {"gating": "topk_softmax"},
        {"gating": "sigmoid", "scaling": 2.5, "n_shared": 1},
        {"n_shared": 2},
    ],
)
def test_layer_matches_per_token_loop(kw):
    layer = make_layer(**kw)
    if layer.gating == "sigmoid":
        with torch.no_grad():
            layer.expert_bias.copy_(torch.linspace(-0.3, 0.3, 6))
    x = inputs()
    with torch.no_grad():
        out = layer(x)
    assert out.output.shape == x.shape and out.output.dtype == x.dtype
    torch.testing.assert_close(out.output, ref_layer_output(layer, x), rtol=1e-10, atol=1e-10)
    assert out.logits.shape == (21, 6)
    assert bool(out.kept.all())


@pytest.mark.parametrize("priority", ["position", "score"])
def test_layer_with_capacity_drops_exactly(priority):
    layer = make_layer(capacity_factor=1.0, priority=priority)
    x = inputs(seed=2)
    with torch.no_grad():
        out = layer(x)
        cap = math.ceil(1.0 * 21 * 2 / 6)
        expected_kept = ref_kept(out.routing.indices, out.routing.weights, 6, cap, priority)
        assert torch.equal(out.kept, expected_kept)
        assert not bool(out.kept.all())  # this routing overflows at capacity factor 1
        torch.testing.assert_close(out.output, ref_layer_output(layer, x, expected_kept), rtol=1e-10, atol=1e-10)


def test_fully_dropped_token_outputs_zero():
    layer = make_layer(capacity_factor=0.01)  # capacity 1 per expert
    x = inputs(seed=3)
    with torch.no_grad():
        out = layer(x)
    dropped = ~out.kept.any(-1)
    assert bool(dropped.any())
    assert float(out.output.reshape(-1, 12)[dropped].abs().max()) == 0.0


def test_one_call_per_expert_and_none_for_idle_experts():
    layer = make_layer(top_k=1)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[4, :] = 5.0  # with positive inputs every token picks expert 4
    calls = [0] * 6
    for e, ex in enumerate(layer.experts):
        ex.register_forward_hook(lambda *_, e=e: calls.__setitem__(e, calls[e] + 1))
    x = inputs(seed=4).abs()
    with torch.no_grad():
        layer(x)
    assert calls == [0, 0, 0, 0, 1, 0]


def test_layer_float32_and_backward():
    layer = make_layer().float()
    x = inputs(seed=5).float().requires_grad_(True)
    out = layer(x)
    assert out.output.dtype == torch.float32
    loss = out.output.pow(2).mean() + 0.01 * load_balancing_loss(out.logits, out.routing.indices, 6)
    loss.backward()
    assert layer.router.weight.grad is not None and float(layer.router.weight.grad.abs().sum()) > 0
    assert x.grad is not None


def test_layer_does_not_mutate_input():
    layer = make_layer(n_shared=1)
    x = inputs(seed=6)
    x0 = x.clone()
    with torch.no_grad():
        layer(x)
    assert torch.equal(x, x0)


def test_expert_is_swiglu():
    torch.manual_seed(0)
    ex = Expert(4, 6).double()
    x = inputs((5, 4), seed=7)
    expected = ex.down_proj(F.silu(ex.gate_proj(x)) * ex.up_proj(x))
    torch.testing.assert_close(ex(x), expected)


# ---------------------------------------------------------------- losses and bias
def test_aux_loss_is_one_when_balanced():
    z = torch.zeros(8, 4, dtype=torch.float64)
    idx = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [1, 0], [3, 2], [1, 0], [3, 2]])
    torch.testing.assert_close(load_balancing_loss(z, idx, 4), torch.tensor(1.0, dtype=torch.float64))


def test_aux_loss_matches_formula_and_collapse_value():
    z = logits_for(t=60, e=6, seed=12)
    r = route(z, 2)
    f = torch.bincount(r.indices.reshape(-1), minlength=6).double() / 120
    p = torch.softmax(z, -1).mean(0)
    torch.testing.assert_close(load_balancing_loss(z, r.indices, 6), 6 * (f * p).sum(), rtol=1e-12, atol=0)
    # every token on expert 0 with probability ~1: the loss tends to E
    zc = torch.full((10, 6), -30.0, dtype=torch.float64)
    zc[:, 0] = 30.0
    value = float(load_balancing_loss(zc, torch.zeros(10, 1, dtype=torch.int64), 6))
    assert value == pytest.approx(6.0, rel=1e-9)


def test_aux_loss_gradient_only_through_probabilities():
    z = logits_for(t=30, e=5, seed=13).requires_grad_(True)
    idx = route(z.detach(), 2).indices
    load_balancing_loss(z, idx, 5).backward()
    f = torch.bincount(idx.reshape(-1), minlength=5).double() / 60
    zz = z.detach().clone().requires_grad_(True)
    (5 * (f * torch.softmax(zz, -1).mean(0)).sum()).backward()
    torch.testing.assert_close(z.grad, zz.grad, rtol=1e-12, atol=1e-15)


def test_aux_loss_errors():
    z = logits_for(t=4, e=3)
    with pytest.raises(ValueError):
        load_balancing_loss(z, torch.zeros(4, 1, dtype=torch.int64), 4)
    with pytest.raises(ValueError):
        load_balancing_loss(z, torch.zeros(5, 1, dtype=torch.int64), 3)
    with pytest.raises(ValueError):
        load_balancing_loss(z, torch.full((4, 1), 3, dtype=torch.int64), 3)


def test_z_loss_matches_formula_and_shift():
    z = logits_for(seed=14)
    expected = torch.logsumexp(z, -1).pow(2).mean()
    torch.testing.assert_close(router_z_loss(z), expected, rtol=1e-12, atol=0)
    # softmax ignores a common shift, the z-loss does not
    assert float(router_z_loss(z + 10)) > float(router_z_loss(z)) + 50
    assert router_z_loss(z.float()).dtype == torch.float32


def test_update_bias_signs_and_no_mutation():
    idx = torch.tensor([[0, 1], [0, 2], [0, 1], [3, 1]])  # loads 3, 3, 1, 1; mean 2
    bias = torch.tensor([0.5, 0.0, 0.0, -0.5])
    b0 = bias.clone()
    new = update_expert_bias(bias, idx, 4, 0.1)
    torch.testing.assert_close(new, torch.tensor([0.4, -0.1, 0.1, -0.4]))
    assert torch.equal(bias, b0) and new.dtype == bias.dtype


def test_update_bias_balanced_expert_unchanged_and_idle_expert_raised():
    idx = torch.tensor([[0], [0], [1], [1], [2], [2]])  # loads 2, 2, 2, 0 with E = 4: mean 1.5
    new = update_expert_bias(torch.zeros(4, dtype=torch.float64), idx, 4, 0.01)
    torch.testing.assert_close(new, torch.tensor([-0.01, -0.01, -0.01, 0.01], dtype=torch.float64))
    idx2 = torch.tensor([[0], [1], [2], [3]])
    assert torch.equal(update_expert_bias(torch.zeros(4), idx2, 4, 0.5), torch.zeros(4))


def test_update_bias_fractional_mean_load():
    # loads 2 and 1 with mean 1.5: expert 1 is underloaded even though its load equals floor(mean)
    new = update_expert_bias(torch.zeros(2, dtype=torch.float64), torch.tensor([[0], [0], [1]]), 2, 0.1)
    torch.testing.assert_close(new, torch.tensor([-0.1, 0.1], dtype=torch.float64))


def test_bias_balancing_loop_evens_out_a_skewed_router():
    z = logits_for(t=512, e=8, seed=15)
    z[:, 0] += 2.0  # expert 0 is everyone's favourite
    bias = torch.zeros(8, dtype=torch.float64)
    before = torch.bincount(route(z, 2, "sigmoid").indices.reshape(-1), minlength=8)
    for _ in range(300):
        bias = update_expert_bias(bias, route(z, 2, "sigmoid", bias=bias).indices, 8, 0.01)
    after = torch.bincount(route(z, 2, "sigmoid", bias=bias).indices.reshape(-1), minlength=8)
    assert int(before.max()) > 300
    assert int(after.max()) < 1.2 * 128 and int(after.min()) > 0.8 * 128


def test_update_bias_errors():
    idx = torch.tensor([[0], [1]])
    with pytest.raises(ValueError):
        update_expert_bias(torch.zeros(3), idx, 2, 0.1)
    with pytest.raises(ValueError):
        update_expert_bias(torch.zeros(2), idx, 2, -0.1)
    with pytest.raises(ValueError):
        update_expert_bias(torch.zeros(2), torch.tensor([[2]]), 2, 0.1)


def test_scaling_applies_to_every_gating():
    z = logits_for(seed=20)
    for gating in ("softmax_topk", "topk_softmax", "sigmoid"):
        a, b = route(z, 2, gating), route(z, 2, gating, scaling=2.5)
        assert torch.equal(a.indices, b.indices)
        torch.testing.assert_close(b.weights, 2.5 * a.weights, rtol=1e-12, atol=0)


def test_route_bfloat16_logits_compute_in_float32():
    z = logits_for(seed=21).bfloat16()
    for gating in ("softmax_topk", "topk_softmax", "sigmoid"):
        assert route(z, 2, gating).weights.dtype == torch.float32, gating
