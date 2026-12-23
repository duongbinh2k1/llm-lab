import copy

import pytest
import torch
import torch.nn.functional as F
from finetune import (
    ADAM_EPS,
    BETAS,
    EvalPoint,
    FinetuneConfig,
    evaluate_bits,
    finetune,
    freeze_except,
    interpolate_weights,
    l2_sp_penalty,
    layer_index,
    llrd_param_groups,
    load_pretrained,
    lr_factor,
    mixed_batch,
    sample_windows,
    select_checkpoint,
    snapshot,
)
from model import ModelConfig, build_model
from torch import nn

torch.set_num_threads(1)
V, L = 11, 2
TINY = ModelConfig(vocab_size=V, d_model=16, n_layers=L, n_heads=2, n_kv_heads=1, d_ff=40)
TIED = ModelConfig(vocab_size=V, d_model=16, n_layers=L, n_heads=2, n_kv_heads=1, d_ff=40, tie_embeddings=True)
BIGGER = ModelConfig(vocab_size=V + 3, d_model=16, n_layers=L, n_heads=2, n_kv_heads=1, d_ff=40)


def tiny(seed=0, config=TINY):
    return build_model(config, seed)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def noise(n=400, seed=0, low=0, high=V):
    return torch.randint(low, high, (n,), generator=gen(seed))


def params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- loading a checkpoint
def test_load_copies_every_tensor_and_reports_nothing_special():
    source, model = tiny(1), tiny(2)
    report = load_pretrained(model, source.state_dict())
    assert report.missing == () and report.resized == ()
    assert same(params(model), params(source))


def test_load_copies_rather_than_shares_the_checkpoint():
    state = copy.deepcopy(tiny(1).state_dict())
    keep = copy.deepcopy(state)
    model = tiny(2)
    load_pretrained(model, state)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    assert same(state, keep)


def test_a_grown_vocabulary_keeps_old_rows_and_starts_new_rows_at_the_mean():
    state = copy.deepcopy(tiny(1).state_dict())
    model = tiny(2, BIGGER)
    report = load_pretrained(model, state)
    assert report.resized == ("embed.weight", "lm_head.weight") and report.missing == ()
    for name in report.resized:
        new = model.state_dict()[name]
        assert torch.equal(new[:V], state[name])
        for row in new[V:]:
            assert torch.allclose(row, state[name].mean(0), atol=1e-6)


def test_a_grown_model_gives_the_old_logits_for_the_old_tokens():
    source, model = tiny(1), tiny(2, BIGGER)
    load_pretrained(model, source.state_dict())
    ids = noise(24).view(2, 12)
    assert torch.allclose(model(ids)[..., :V], source(ids), atol=1e-5)


def test_missing_keys_are_an_error_unless_allowed():
    state = tiny(1).state_dict()
    del state["lm_head.weight"]
    model = tiny(2)
    before = params(model)
    with pytest.raises(RuntimeError):
        load_pretrained(model, state)
    assert same(params(model), before)
    report = load_pretrained(model, state, allow_missing=["lm_head.weight"])
    assert report.missing == ("lm_head.weight",)
    assert torch.equal(model.lm_head.weight, before["lm_head.weight"])
    assert torch.equal(model.embed.weight, state["embed.weight"])


def test_missing_keys_are_reported_in_model_order():
    state = tiny(1).state_dict()
    del state["norm.weight"], state["embed.weight"]
    report = load_pretrained(tiny(2), state, allow_missing=["norm.weight", "embed.weight", "not.needed"])
    assert report.missing == ("embed.weight", "norm.weight")


def test_unexpected_keys_are_an_error_even_when_something_is_allowed_to_be_missing():
    state = dict(tiny(1).state_dict())
    state["model.embed.weight"] = state.pop("embed.weight")
    model = tiny(2)
    before = params(model)
    with pytest.raises(RuntimeError):
        load_pretrained(model, state, allow_missing=["embed.weight"])
    assert same(params(model), before)
    state["embed.weight"] = state.pop("model.embed.weight")
    load_pretrained(model, state)
    assert not same(params(model), before)


def test_a_shape_error_leaves_the_model_unchanged():
    good = tiny(1).state_dict()
    model = tiny(2)
    before = params(model)
    bad_cases = {
        "norm.weight": torch.ones(17),  # not a resizable matrix
        "lm_head.weight": torch.zeros(V + 1, 16),  # more rows in the checkpoint than in the model
        "embed.weight": torch.zeros(V - 1, 15),  # different width
        "blocks.1.q_proj.weight": torch.zeros(8, 16),  # grows, but is not a token matrix
    }
    for key, value in bad_cases.items():
        with pytest.raises(RuntimeError):
            load_pretrained(model, {**good, key: value})
        assert same(params(model), before)
    load_pretrained(model, good)
    assert torch.equal(model.norm.weight, good["norm.weight"]) and not same(params(model), before)


# ---------------------------------------------------------------- freezing
def test_freeze_except_trains_exactly_the_named_subtrees():
    model = tiny()
    count = freeze_except(model, ["blocks.1", "norm", "lm_head"])
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trained == {n for n, _ in model.named_parameters() if n.startswith(("blocks.1.", "norm.", "lm_head."))}
    assert count == sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_prefixes_stop_at_a_dot():
    model = nn.Module()
    model.blocks = nn.ModuleList(nn.Linear(2, 2, bias=False) for _ in range(12))
    assert freeze_except(model, ["blocks.1"]) == 4
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ["blocks.1.weight"]


def test_freeze_except_can_unfreeze_and_accepts_full_names():
    model = tiny()
    freeze_except(model, ["norm"])
    assert freeze_except(model, ["embed.weight"]) == V * 16
    assert model.embed.weight.requires_grad and not model.norm.weight.requires_grad
    assert freeze_except(model, []) == 0


def test_a_tied_head_cannot_be_trained_alone():
    model = tiny(config=TIED)
    with pytest.raises(ValueError):
        freeze_except(model, ["norm", "lm_head"])
    assert all(p.requires_grad for p in model.parameters())


# ---------------------------------------------------------------- layer-wise learning-rate decay
def test_layer_index_counts_from_the_embedding():
    names = ["embed.weight", "blocks.0.q_proj.weight", "blocks.11.mlp_norm.weight", "norm.weight", "lm_head.weight"]
    assert [layer_index(n, 12) for n in names] == [0, 1, 12, 13, 13]


def test_llrd_rates_follow_the_depth():
    model = tiny()
    groups = llrd_param_groups(model, L, 1e-3, 0.5, 0.1)
    rate = {id(p): g["lr"] for g in groups for p in g["params"]}
    for name, p in model.named_parameters():
        assert rate[id(p)] == pytest.approx(1e-3 * 0.5 ** (L + 1 - layer_index(name, L)), rel=1e-12)
    assert rate[id(model.lm_head.weight)] == pytest.approx(1e-3)
    assert rate[id(model.embed.weight)] == pytest.approx(1e-3 / 8)
    assert all(g["peak_lr"] == g["lr"] for g in groups)


def test_llrd_groups_are_ordered_and_split_by_dimension():
    model = tiny()
    groups = llrd_param_groups(model, L, 1e-3, 0.8, 0.1)
    # embedding (decayed only), then a decayed and an undecayed group for each block and for the top
    assert [g["weight_decay"] for g in groups] == [0.1, 0.1, 0.0, 0.1, 0.0, 0.1, 0.0]
    for g in groups:
        assert all((p.ndim >= 2) == (g["weight_decay"] > 0) for p in g["params"])
    order = [id(p) for n, p in model.named_parameters() if n.startswith("blocks.0.") and p.ndim >= 2]
    assert [id(p) for p in groups[1]["params"]] == order


def test_weight_decay_follows_the_number_of_dimensions_not_the_name():
    model = nn.ModuleDict({"blocks": nn.ModuleList([nn.Linear(3, 2)]), "norm": nn.LayerNorm(2)})
    groups = llrd_param_groups(model, 1, 1e-3, 0.5, 0.1)
    decay = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert decay[id(model["blocks"][0].bias)] == 0.0 and decay[id(model["blocks"][0].weight)] == 0.1


def test_llrd_groups_hold_each_trainable_parameter_once():
    model = tiny(config=TIED)
    freeze_except(model, ["embed", "blocks.1"])
    groups = llrd_param_groups(model, L, 1e-3, 0.9, 0.1)
    listed = [id(p) for g in groups for p in g["params"]]
    assert sorted(listed) == sorted(id(p) for p in model.parameters() if p.requires_grad)
    assert all(g["params"] for g in groups) and len(groups) == 3
    assert groups[0]["lr"] == pytest.approx(1e-3 * 0.9**3)


def test_llrd_rejects_a_decay_outside_zero_one():
    for decay in (0.0, -0.5, 1.1):
        with pytest.raises(ValueError):
            llrd_param_groups(tiny(), L, 1e-3, decay, 0.1)


# ---------------------------------------------------------------- L2-SP
def test_penalty_is_zero_at_the_start_and_quadratic_afterwards():
    model = tiny()
    ref = snapshot(model)
    assert l2_sp_penalty(model, ref, 3.0, 1.0).item() == 0.0
    with torch.no_grad():
        model.norm.weight.add_(0.5)
    assert l2_sp_penalty(model, ref, 3.0, 1.0).item() == pytest.approx(3.0 / 2 * 16 * 0.25, rel=1e-5)


def test_penalty_gradient_pulls_back_to_the_reference():
    model = tiny()
    ref = snapshot(model)
    with torch.no_grad():
        model.lm_head.weight.add_(0.1)
    l2_sp_penalty(model, ref, 2.0, 0.0).backward()
    assert torch.allclose(model.lm_head.weight.grad, torch.full((V, 16), 0.2), atol=1e-6)
    assert all(not t.requires_grad and t.grad is None for t in ref.values())


def test_parameters_without_a_reference_are_pulled_to_zero():
    model = tiny()
    ref = snapshot(model)
    head = ref.pop("lm_head.weight")
    expected = 0.7 / 2 * head.pow(2).sum().item()
    assert l2_sp_penalty(model, ref, 5.0, 0.7).item() == pytest.approx(expected, rel=1e-5)


def test_penalty_ignores_frozen_parameters():
    model = tiny()
    ref = snapshot(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    freeze_except(model, ["norm"])
    assert l2_sp_penalty(model, ref, 2.0, 2.0).item() == pytest.approx(16.0, rel=1e-5)
    assert snapshot(model).keys() == {"norm.weight"}


def test_penalty_ignores_a_frozen_parameter_without_a_reference():
    model = tiny()
    ref = snapshot(model)
    del ref["lm_head.weight"]
    freeze_except(model, ["norm"])
    assert l2_sp_penalty(model, ref, 2.0, 2.0).item() == 0.0


def test_penalty_sends_no_gradient_into_the_reference():
    model, start = tiny(1), tiny(2)
    ref = dict(start.named_parameters())
    l2_sp_penalty(model, ref, 2.0, 0.0).backward()
    assert model.norm.weight.grad is not None and all(p.grad is None for p in start.parameters())


def test_snapshot_does_not_follow_the_model():
    model = tiny()
    ref = snapshot(model)
    before = params(model)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(2.0)
    assert same(ref, before) and all(not t.requires_grad for t in ref.values())


# ---------------------------------------------------------------- rehearsal batches
def test_mixed_batch_draws_target_then_source_from_one_generator():
    target, source = noise(seed=1), noise(seed=2)
    x, y = mixed_batch(target, source, 6, 2, 8, gen(5))
    g = gen(5)
    tx, ty = sample_windows(target, 4, 8, g)
    sx, sy = sample_windows(source, 2, 8, g)
    assert torch.equal(x, torch.cat([tx, sx])) and torch.equal(y, torch.cat([ty, sy]))


def test_mixed_batch_without_a_domain_makes_one_draw():
    target, source = noise(seed=1), noise(seed=2)
    for n_source, tokens in ((0, target), (6, source)):
        g, ref = gen(5), gen(5)
        x, _ = mixed_batch(target, source, 6, n_source, 8, g)
        assert torch.equal(x, sample_windows(tokens, 6, 8, ref)[0])
        assert torch.equal(g.get_state(), ref.get_state())
    x, _ = mixed_batch(target, None, 3, 0, 8, gen())
    assert x.shape == (3, 8)


def test_mixed_batch_errors():
    t = noise()
    for source, n_source in ((t, -1), (t, 5), (None, 1)):
        with pytest.raises(ValueError):
            mixed_batch(t, source, 4, n_source, 8, gen())


# ---------------------------------------------------------------- the loop
def reference_finetune(model, target, config, source=None):
    """An independent loop, one AdamW group per parameter."""
    g = gen(config.seed)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    start = {n: p.detach().clone() for n, p in named}
    rates = [config.peak_lr * config.layer_decay ** (L + 1 - layer_index(n, L)) for n, _ in named]
    opt = torch.optim.AdamW(
        [{"params": [p], "weight_decay": config.weight_decay if p.ndim >= 2 else 0.0} for _, p in named],
        lr=1.0,
        betas=BETAS,
        eps=ADAM_EPS,
    )
    for step in range(config.steps):
        for group, rate in zip(opt.param_groups, rates, strict=True):
            group["lr"] = rate * lr_factor(step, config.warmup_steps, config.steps)
        x, y = sample_windows(target, config.batch_size - config.n_source, config.context, g)
        if config.n_source:
            sx, sy = sample_windows(source, config.n_source, config.context, g)
            x, y = torch.cat([x, sx]), torch.cat([y, sy])
        opt.zero_grad()
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        loss = loss + config.l2_sp / 2 * sum((p - start[n]).pow(2).sum() for n, p in named)
        loss.backward()
        nn.utils.clip_grad_norm_([p for _, p in named], config.max_grad_norm)
        opt.step()


def config(**kw):
    base = {"steps": 6, "batch_size": 4, "context": 8, "peak_lr": 5e-3, "warmup_steps": 2, "eval_every": 4}
    return FinetuneConfig(**{**base, **kw})


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"layer_decay": 0.5, "weight_decay": 0.3},
        {"n_source": 1, "seed": 3},
        {"l2_sp": 0.5, "max_grad_norm": 0.2},
    ],
)
def test_finetune_matches_an_independent_loop(options):
    target, source = noise(seed=1), noise(seed=2)
    a, b = tiny(), tiny()
    finetune(a, L, target, target[:60], source[:60], config(**options), source=source)
    reference_finetune(b, target, config(**options), source)
    for (name, p), q in zip(a.named_parameters(), b.parameters(), strict=True):
        assert torch.allclose(p, q, atol=2e-5), name


def test_history_has_the_start_the_multiples_and_the_end_once():
    t = noise()
    for steps, expected in ((6, [0, 4, 6]), (8, [0, 4, 8]), (3, [0, 3])):
        history = finetune(tiny(), L, t, t[:40], t[40:90], config(steps=steps, warmup_steps=1))
        assert [p.step for p in history] == expected


def test_history_scores_target_and_source_with_the_current_weights():
    t, s = noise(seed=1), noise(seed=2)
    model = tiny()
    first = evaluate_bits(model, t[:70], 8), evaluate_bits(model, s[:50], 8)
    history = finetune(model, L, t, t[:70], s[:50], config())
    assert (history[0].target_bits, history[0].source_bits) == pytest.approx(first, abs=1e-6)
    last = evaluate_bits(model, t[:70], 8), evaluate_bits(model, s[:50], 8)
    assert (history[-1].target_bits, history[-1].source_bits) == pytest.approx(last, abs=1e-6)
    assert model.training


def test_finetune_leaves_frozen_parameters_and_the_data_alone():
    t = noise()
    keep = t.clone()
    model = tiny()
    freeze_except(model, ["lm_head"])
    before = params(model)
    finetune(model, L, t, t[:40], t[:40], config(weight_decay=0.5))
    after = params(model)
    assert [n for n in before if not torch.equal(before[n], after[n])] == ["lm_head.weight"]
    assert torch.equal(t, keep)


def test_finetune_does_not_depend_on_the_global_generator():
    t = noise()
    results = []
    for seed in (0, 1):
        model = tiny()
        torch.manual_seed(seed)
        finetune(model, L, t, t[:40], t[:40], config())
        results.append(params(model))
    assert all(torch.allclose(results[0][k], results[1][k], atol=1e-6) for k in results[0])


def test_finetune_errors():
    t = noise()
    for bad in ({"steps": 0}, {"eval_every": 0}, {"n_source": 1}):
        with pytest.raises(ValueError):
            finetune(tiny(), L, t, t[:40], t[:40], config(**bad))


# ---------------------------------------------------------------- choosing a checkpoint
def test_select_checkpoint_respects_the_budget():
    history = [EvalPoint(0, 4.0, 2.0), EvalPoint(10, 3.0, 2.1), EvalPoint(20, 2.5, 2.4), EvalPoint(30, 2.4, 3.0)]
    assert select_checkpoint(history, 0.0).step == 0
    assert select_checkpoint(history, 0.2).step == 10
    assert select_checkpoint(history, 0.5).step == 20
    assert select_checkpoint(history, 5.0).step == 30


def test_the_budget_is_inclusive_and_counted_from_the_start():
    history = [EvalPoint(0, 4.0, 2.0), EvalPoint(10, 3.0, 1.5), EvalPoint(20, 2.5, 2.25), EvalPoint(30, 2.0, 2.5)]
    assert select_checkpoint(history, 0.25).step == 20


def test_select_checkpoint_prefers_the_earliest_on_a_tie_and_skips_overfitting():
    history = [EvalPoint(0, 4.0, 2.0), EvalPoint(10, 2.5, 2.0), EvalPoint(20, 2.5, 1.9), EvalPoint(30, 2.8, 1.8)]
    assert select_checkpoint(history, 1.0) is history[1]
    for args in (([], 1.0), (history, -0.1)):
        with pytest.raises(ValueError):
            select_checkpoint(*args)


# ---------------------------------------------------------------- weight interpolation
def test_interpolation_endpoints_and_midpoint():
    a, b = tiny(1).state_dict(), tiny(2).state_dict()
    assert same(interpolate_weights(a, b, 0.0), dict(a))
    end = interpolate_weights(a, b, 1.0)
    assert end.keys() == b.keys() and all(torch.allclose(end[k], b[k], atol=1e-6) for k in b)
    mid = interpolate_weights(a, b, 0.25)
    for k in a:
        assert torch.allclose(mid[k], 0.75 * a[k] + 0.25 * b[k], atol=1e-7)


def test_interpolation_returns_new_tensors_and_keeps_dtypes():
    a = {"w": torch.ones(3, dtype=torch.bfloat16), "steps": torch.tensor(3)}
    b = {"w": torch.zeros(3, dtype=torch.bfloat16), "steps": torch.tensor(9)}
    out = interpolate_weights(a, b, 0.5)
    assert out["w"].dtype == torch.bfloat16 and out["w"].tolist() == [0.5] * 3
    assert out["steps"].item() == 9 and out["steps"].dtype == torch.int64
    out["w"].zero_()
    out["steps"].zero_()
    assert a["w"].tolist() == [1.0] * 3 and b["steps"].item() == 9


def test_interpolation_keeps_the_dtype_of_the_base():
    a, b = {"w": torch.ones(3)}, {"w": torch.zeros(3, dtype=torch.float64)}
    assert interpolate_weights(a, b, 0.5)["w"].dtype == torch.float32
    assert interpolate_weights(b, a, 0.5)["w"].dtype == torch.float64


def test_interpolation_errors():
    a = {"w": torch.ones(3)}
    for b, alpha in (({"v": torch.ones(3)}, 0.5), ({"w": torch.ones(1)}, 0.5), (a, -0.1), (a, 1.5)):
        with pytest.raises(ValueError):
            interpolate_weights(a, b, alpha)


# ---------------------------------------------------------------- all together: forgetting on two Markov sources
def markov(shift, n, seed):
    """Token t+1 = t + shift with probability 0.9, else uniform: entropy about 0.8 bits per token."""
    g = gen(seed)
    jump = torch.rand(n, generator=g) > 0.9
    uniform = torch.randint(0, V, (n,), generator=g)
    tokens = [0]
    for i in range(1, n):
        tokens.append(int(uniform[i]) if jump[i] else (tokens[-1] + shift) % V)
    return torch.tensor(tokens)


@pytest.fixture(scope="module")
def two_domains():
    source, target = markov(1, 4000, 0), markov(4, 4000, 1)
    model = tiny()
    pre = FinetuneConfig(steps=200, batch_size=16, context=16, peak_lr=1e-2, warmup_steps=10, eval_every=200)
    finetune(model, L, source[:3000], target[3000:], source[3000:], pre)
    return model.state_dict(), source, target


def tune(two_domains, **kw):
    state, source, target = two_domains
    model = tiny(5)
    load_pretrained(model, state)
    cfg = FinetuneConfig(**{"steps": 120, "batch_size": 16, "context": 16, "peak_lr": 5e-3, "warmup_steps": 5, **kw})
    history = finetune(model, L, target[:3000], target[3000:], source[3000:], cfg, source=source[:3000])
    return model, history


def test_plain_finetuning_learns_the_target_and_forgets_the_source(two_domains):
    _, history = tune(two_domains)
    assert history[0].source_bits < 1.6 and history[0].target_bits > 3.0
    assert history[-1].target_bits < 1.8 and history[-1].source_bits > history[0].source_bits + 1.0


def test_l2_sp_and_a_smaller_rate_forget_less(two_domains):
    _, plain = tune(two_domains)
    for option in ({"l2_sp": 1.0}, {"peak_lr": 3e-4}):
        _, gentle = tune(two_domains, **option)
        assert gentle[-1].source_bits < plain[-1].source_bits - 0.3
        assert gentle[-1].target_bits > plain[-1].target_bits


def test_rehearsal_keeps_both_domains(two_domains):
    _, plain = tune(two_domains)
    _, mixed = tune(two_domains, n_source=4)
    assert mixed[-1].source_bits < plain[-1].source_bits - 2.0
    assert mixed[-1].target_bits < 1.8


def test_the_weights_halfway_trade_one_domain_for_the_other(two_domains):
    state, source, target = two_domains
    tuned, history = tune(two_domains)
    middle = tiny()
    middle.load_state_dict(interpolate_weights(state, tuned.state_dict(), 0.5))
    assert evaluate_bits(middle, source[3000:], 16) < history[-1].source_bits - 1.0
    assert evaluate_bits(middle, target[3000:], 16) < history[0].target_bits - 2.0
