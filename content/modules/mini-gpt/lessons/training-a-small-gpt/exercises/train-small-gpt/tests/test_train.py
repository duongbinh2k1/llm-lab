import copy
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from model import GPT, ModelConfig, build_model
from torch import nn
from train import (
    ADAM_EPS,
    BETAS,
    EvalResult,
    StepStats,
    TrainConfig,
    decay_param_groups,
    evaluate_bits,
    lr_at,
    make_optimizer,
    overfit_batch,
    sample_windows,
    train,
    train_step,
)

TINY = ModelConfig(vocab_size=11, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=40)


def tiny_model(seed=0, dtype=torch.float64):
    return build_model(TINY, seed).to(dtype)


def stream(n=300, vocab=11, seed=0):
    return torch.randint(0, vocab, (n,), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- random contiguous windows
def test_sample_windows_follow_the_exact_procedure():
    tokens = stream()
    x, y = sample_windows(tokens, 5, 8, torch.Generator().manual_seed(3))
    starts = torch.randint(0, 300 - 8, (5,), generator=torch.Generator().manual_seed(3))
    for i, s in enumerate(starts.tolist()):
        assert x[i].tolist() == tokens[s : s + 8].tolist()
        assert y[i].tolist() == tokens[s + 1 : s + 9].tolist()
    assert x.shape == y.shape == (5, 8) and x.dtype == y.dtype == torch.int64


def test_sample_windows_advance_the_generator_once_per_call():
    g = torch.Generator().manual_seed(1)
    tokens = stream()
    first = sample_windows(tokens, 4, 6, g)[0]
    second = sample_windows(tokens, 4, 6, g)[0]
    ref = torch.Generator().manual_seed(1)
    torch.randint(0, 294, (4,), generator=ref)
    s2 = torch.randint(0, 294, (4,), generator=ref)
    assert not torch.equal(first, second)
    assert second[:, 0].tolist() == tokens[s2].tolist()


def test_sample_windows_can_reach_the_last_window_only():
    tokens = torch.arange(9)
    x, y = sample_windows(tokens, 50, 8, torch.Generator().manual_seed(0))
    assert (x == torch.arange(8)).all() and (y == torch.arange(1, 9)).all()
    x, _ = sample_windows(torch.arange(12), 400, 8, torch.Generator().manual_seed(0))
    assert set(x[:, 0].tolist()) == {0, 1, 2, 3}


def test_sample_windows_copy_and_ignore_the_global_generator():
    tokens = stream()
    keep = tokens.clone()
    torch.manual_seed(0)
    a = sample_windows(tokens, 3, 5, torch.Generator().manual_seed(9))
    torch.manual_seed(1)
    b = sample_windows(tokens, 3, 5, torch.Generator().manual_seed(9))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    a[0].fill_(-1)
    assert torch.equal(tokens, keep)


def test_sample_windows_accept_lists_and_reject_bad_input():
    x, _ = sample_windows([1, 2, 3, 4], 2, 3, torch.Generator().manual_seed(0))
    assert x.tolist() == [[1, 2, 3], [1, 2, 3]]
    for args in [(stream(8), 2, 8), (stream(), 0, 4), (stream(), 2, 0)]:
        with pytest.raises(ValueError):
            sample_windows(*args, torch.Generator())
    with pytest.raises(ValueError):
        sample_windows(torch.zeros(4, 4, dtype=torch.long), 1, 2, torch.Generator())


def test_windows_are_shifted_copies_of_one_contiguous_slice():
    tokens = torch.arange(1000) * 7
    x, y = sample_windows(tokens, 64, 20, torch.Generator().manual_seed(5))
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert ((x[:, 1:] - x[:, :-1]) == 7).all() and (y[:, -1] - x[:, -1] == 7).all()


# ---------------------------------------------------------------- parameter groups
def test_decay_groups_split_by_dimension_and_count_tied_weights_once():
    model = GPT(TINY)
    decay, no_decay = decay_param_groups(model, 0.1)
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay["params"]) and all(p.ndim == 1 for p in no_decay["params"])
    assert sum(1 for p in decay["params"] if p is model.embed.weight) == 1
    assert len(no_decay["params"]) == 2 * TINY.n_layers + 1
    unique = list(model.parameters())
    assert len(decay["params"]) + len(no_decay["params"]) == len(unique)
    order = [id(p) for _, p in model.named_parameters() if p.ndim >= 2]
    assert [id(p) for p in decay["params"]] == order


def test_decay_groups_skip_frozen_parameters_and_reject_negative_decay():
    model = GPT(TINY)
    model.norm.weight.requires_grad_(False)
    _, no_decay = decay_param_groups(model, 0.0)
    assert all(p is not model.norm.weight for p in no_decay["params"])
    with pytest.raises(ValueError):
        decay_param_groups(model, -0.1)


def test_make_optimizer_uses_the_groups_and_hyperparameters():
    model = GPT(TINY)
    opt = make_optimizer(model, 3e-3, 0.1)
    assert isinstance(opt, torch.optim.AdamW) and len(opt.param_groups) == 2
    assert opt.param_groups[0]["betas"] == BETAS and opt.param_groups[0]["eps"] == ADAM_EPS
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]


# ---------------------------------------------------------------- learning rate schedule
def test_lr_warmup_then_cosine_to_the_floor():
    kw = {"peak_lr": 1e-3, "warmup_steps": 10, "total_steps": 110, "min_lr": 1e-4}
    assert lr_at(0, **kw) == pytest.approx(1e-4, abs=1e-15)
    assert lr_at(4, **kw) == pytest.approx(5e-4, abs=1e-15)
    assert lr_at(9, **kw) == pytest.approx(1e-3, abs=1e-15)
    assert lr_at(10, **kw) == pytest.approx(1e-3, abs=1e-15)
    assert lr_at(60, **kw) == pytest.approx(5.5e-4, abs=1e-15)
    assert lr_at(35, **kw) == pytest.approx(1e-4 + 0.45e-3 * (1 + math.cos(math.pi / 4)), abs=1e-15)
    assert lr_at(110, **kw) == pytest.approx(1e-4, abs=1e-15) and lr_at(500, **kw) == 1e-4


def test_lr_without_warmup_starts_at_the_peak_and_never_increases():
    lrs = [lr_at(s, 2e-3, 0, 50, 2e-4) for s in range(60)]
    assert lrs[0] == 2e-3
    assert all(b <= a + 1e-18 for a, b in itertools.pairwise(lrs))


def test_lr_errors():
    for args in [
        (0, 1e-3, 10, 10, 0.0),
        (-1, 1e-3, 1, 10, 0.0),
        (0, 1e-3, 1, 10, 2e-3),
        (0, 1e-3, -1, 10, 0.0),
        (0, 1e-3, 1, 10, -1e-4),
    ]:
        with pytest.raises(ValueError):
            lr_at(*args)


# ---------------------------------------------------------------- one training step
def reference_step(model, opt, x, y, lr, max_norm):
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    opt.step()
    return loss.item(), float(norm)


def test_train_step_matches_a_reference_step_exactly():
    a, b = tiny_model(), tiny_model()
    x, y = sample_windows(stream(), 4, 12, torch.Generator().manual_seed(0))
    stats = train_step(a, make_optimizer(a, 1e-2, 0.1), x, y, 3e-3, 0.5)
    loss, norm = reference_step(b, make_optimizer(b, 1e-2, 0.1), x, y, 3e-3, 0.5)
    assert isinstance(stats, StepStats) and stats.loss == loss and stats.grad_norm == norm
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)


def test_train_step_reports_the_norm_before_clipping_and_updates_with_the_clipped_gradient():
    model = tiny_model()
    before = copy.deepcopy(model)
    x, y = sample_windows(stream(), 4, 12, torch.Generator().manual_seed(0))
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    stats = train_step(model, opt, x, y, 0.1, 1e-3)
    loss = F.cross_entropy(before(x).flatten(0, 1), y.flatten())
    grads = torch.autograd.grad(loss, list(before.parameters()))
    norm = torch.sqrt(sum((g * g).sum() for g in grads))
    assert stats.grad_norm == pytest.approx(norm.item(), rel=1e-10) and stats.grad_norm > 1e-3
    for p, q, g in zip(model.parameters(), before.parameters(), grads, strict=True):
        torch.testing.assert_close(p, q - 0.1 * g * (1e-3 / (norm + 1e-6)), rtol=0, atol=1e-12)
    assert opt.param_groups[0]["lr"] == 0.1


def test_train_step_puts_the_model_in_train_mode_and_rejects_bad_arguments():
    model = tiny_model()
    model.eval()
    x, y = sample_windows(stream(), 2, 6, torch.Generator().manual_seed(0))
    opt = make_optimizer(model, 1e-3, 0.0)
    train_step(model, opt, x, y, 1e-3, 1.0)
    assert model.training
    with pytest.raises(ValueError):
        train_step(model, opt, x, y, 1e-3, 0.0)
    with pytest.raises(ValueError):
        train_step(model, opt, x, y, -1.0, 1.0)


def test_train_step_loss_is_float32_for_bfloat16_models():
    model = tiny_model(dtype=torch.bfloat16)
    x, y = sample_windows(stream(), 2, 6, torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = F.cross_entropy(model(x).float().flatten(0, 1), y.flatten()).item()
    stats = train_step(model, make_optimizer(model, 1e-3, 0.0), x, y, 1e-3, 1.0)
    assert stats.loss == expected


# ---------------------------------------------------------------- overfit one batch, the loop
def test_overfit_one_batch_drives_the_loss_down():
    torch.manual_seed(0)
    model = build_model(TINY, 0)
    x, y = sample_windows(stream(), 4, 16, torch.Generator().manual_seed(0))
    losses = overfit_batch(model, x, y, steps=150, lr=1e-2)
    assert len(losses) == 150
    assert abs(losses[0] - math.log(TINY.vocab_size)) < 0.05
    assert losses[-1] < 0.1


def test_overfit_batch_equals_constant_lr_steps_without_decay():
    a, b = tiny_model(), tiny_model()
    x, y = sample_windows(stream(), 3, 10, torch.Generator().manual_seed(2))
    losses = overfit_batch(a, x, y, steps=4, lr=5e-3)
    opt = make_optimizer(b, 5e-3, 0.0)
    assert losses == [reference_step(b, opt, x, y, 5e-3, 1.0)[0] for _ in range(4)]
    with pytest.raises(ValueError):
        overfit_batch(a, x, y, steps=0, lr=1e-3)


def test_train_equals_the_reference_loop():
    a, b = tiny_model(), tiny_model()
    tokens = stream(500)
    cfg = TrainConfig(
        steps=12,
        batch_size=3,
        context=10,
        peak_lr=5e-3,
        warmup_steps=3,
        min_lr=5e-4,
        weight_decay=0.05,
        max_grad_norm=0.3,
        seed=4,
    )
    log = train(a, tokens, cfg)
    g = torch.Generator().manual_seed(4)
    opt = make_optimizer(b, 5e-3, 0.05)
    expected = []
    for step in range(12):
        lr = lr_at(step, 5e-3, 3, 12, 5e-4)
        x, y = sample_windows(tokens, 3, 10, g)
        expected.append((reference_step(b, opt, x, y, lr, 0.3), lr))
    assert log.losses == [e[0][0] for e in expected]
    assert log.grad_norms == [e[0][1] for e in expected]
    assert log.lrs == [e[1] for e in expected]
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.equal(p, q)


def test_train_log_has_one_entry_per_step_and_the_scheduled_rates():
    cfg = TrainConfig(steps=7, batch_size=2, context=6, peak_lr=2e-3, warmup_steps=2, min_lr=0.0)
    log = train(tiny_model(), stream(), cfg)
    assert len(log.losses) == len(log.lrs) == len(log.grad_norms) == 7
    assert log.lrs == [lr_at(s, 2e-3, 2, 7, 0.0) for s in range(7)]
    assert all(isinstance(v, float) for v in log.losses + log.grad_norms)


def test_train_ignores_the_global_generator_and_keeps_tokens():
    tokens = stream(400)
    keep = tokens.clone()
    cfg = TrainConfig(steps=5, batch_size=2, context=8, peak_lr=1e-3, warmup_steps=1, min_lr=1e-4, seed=1)
    a, b = tiny_model(), tiny_model()
    torch.manual_seed(123)
    la = train(a, tokens, cfg).losses
    torch.manual_seed(456)
    lb = train(b, tokens, cfg).losses
    assert la == lb and torch.equal(tokens, keep)
    with pytest.raises(ValueError):
        train(a, tokens, TrainConfig(0, 2, 8, 1e-3, 0, 1e-4))


# ---------------------------------------------------------------- sliding-window evaluation
def per_target_bits(model, tokens, context, stride):
    """Independent reference: target t > context is scored in the window that begins at the smallest multiple of
    stride b with b + context >= t, so its context is tokens[b:t]; targets t <= context see tokens[0:t]."""
    total = 0.0
    with torch.no_grad():
        for t in range(1, len(tokens)):
            begin = 0 if t <= context else math.ceil((t - context) / stride) * stride
            logits = model(tokens[None, begin:t])[0, -1]
            total -= torch.log_softmax(logits.double(), -1)[tokens[t]].item()
    return total / (len(tokens) - 1) / math.log(2)


@pytest.mark.parametrize("context,stride", [(8, 8), (8, 3), (8, 1), (5, 4)])
def test_evaluate_bits_matches_the_per_target_reference(context, stride):
    model = tiny_model()
    tokens = stream(40, seed=3)
    result = evaluate_bits(model, tokens, context, stride)
    assert isinstance(result, EvalResult) and result.n_scored == 39
    assert result.bits_per_token == pytest.approx(per_target_bits(model, tokens, context, stride), abs=1e-10)


@pytest.mark.parametrize("length", [2, 3, 9, 10, 11, 17, 33])
def test_evaluate_scores_every_target_once(length):
    for context, stride in [(8, 8), (8, 5), (4, 1)]:
        assert evaluate_bits(tiny_model(), stream(length), context, stride).n_scored == length - 1


def test_evaluate_bits_accepts_a_list_and_counts_from_the_second_token():
    model = tiny_model()
    tokens = stream(30, seed=8)
    from_tensor = evaluate_bits(model, tokens, 8, 8)
    from_list = evaluate_bits(model, tokens.tolist(), 8, 8)
    assert from_list == from_tensor
    first_window = per_target_bits(model, tokens[:9], 8, 8)
    assert evaluate_bits(model, tokens[:9], 8, 8).bits_per_token == pytest.approx(first_window, abs=1e-10)


class Uniform(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.calls = []

    def forward(self, ids):
        self.calls.append(tuple(ids.shape))
        return torch.zeros(*ids.shape, self.vocab)


def test_uniform_model_costs_log2_vocab_and_windows_have_the_right_sizes():
    model = Uniform(11)
    result = evaluate_bits(model, stream(25), 8, 4)
    assert result.bits_per_token == pytest.approx(math.log2(11), abs=1e-12)
    assert model.calls == [(1, 8), (1, 8), (1, 8), (1, 8), (1, 8)]


def test_evaluate_restores_mode_and_rejects_bad_arguments():
    model = tiny_model()
    model.train()
    evaluate_bits(model, stream(20), 8, 4)
    assert model.training
    model.eval()
    evaluate_bits(model, stream(20), 8, 4)
    assert not model.training
    for context, stride in [(8, 0), (8, 9)]:
        with pytest.raises(ValueError):
            evaluate_bits(model, stream(20), context, stride)
    with pytest.raises(ValueError):
        evaluate_bits(model, stream(1), 8, 8)


def test_evaluate_restores_mode_on_error():
    class Boom(Exception):
        pass

    class Broken(nn.Module):
        def forward(self, ids):
            raise Boom

    model = Broken()
    model.train()
    with pytest.raises(Boom):
        evaluate_bits(model, stream(20), 8, 4)
    assert model.training


# ---------------------------------------------------------------- end to end on a source with known entropy
V_MARKOV = 6


def markov_source():
    """Second-order Markov chain over 6 tokens; returns (P, entropy rate, entropy given one previous token)."""
    P = np.random.default_rng(0).dirichlet(np.full(V_MARKOV, 0.3), size=(V_MARKOV, V_MARKOV))
    pi = np.full((V_MARKOV, V_MARKOV), 1 / V_MARKOV**2)
    for _ in range(500):  # stationary distribution of the pairs (a, b) -> (b, c)
        pi = sum(pi[a][:, None] * P[a] for a in range(V_MARKOV))
    joint = pi[:, :, None] * P
    pbc = joint.sum(0)
    h2 = float(-(joint * np.log2(P)).sum())
    h1 = float(-(pbc * np.log2(pbc / pbc.sum(1, keepdims=True))).sum())
    return P, h2, h1


def markov_tokens(P, n, seed):
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(P, axis=-1)
    out = [0, 1]
    for u in rng.random(n - 2):
        out.append(min(int(np.searchsorted(cdf[out[-2], out[-1]], u)), V_MARKOV - 1))
    return torch.tensor(out)


def test_short_training_reaches_the_entropy_rate_of_a_markov_source():
    torch.set_num_threads(1)
    P, h2, h1 = markov_source()
    assert h1 - h2 > 0.7  # the second previous token carries real information
    model = build_model(ModelConfig(V_MARKOV, 32, 2, 2, 1, 64), 0)
    cfg = TrainConfig(steps=1000, batch_size=16, context=32, peak_lr=1e-2, warmup_steps=20, min_lr=1e-3)
    log = train(model, markov_tokens(P, 20000, 1), cfg)
    assert abs(log.losses[0] - math.log(V_MARKOV)) < 0.1
    assert log.lrs[19] == pytest.approx(1e-2) and log.lrs[-1] < 1.01e-3
    held_tokens = markov_tokens(P, 4000, 2)
    held_out = evaluate_bits(model, held_tokens, 32, 16)
    # these seeds: excess 0.004 (0.008-0.011 with 1e-6 init noise); 12 seed choices: at most 0.114
    assert held_out.bits_per_token < h2 + 0.15
    assert held_out.bits_per_token < h1 - 0.5
    chunks = evaluate_bits(model, held_tokens, 4, 4).bits_per_token  # every 4th target sees a single token
    sliding = evaluate_bits(model, held_tokens, 4, 1).bits_per_token
    assert sliding < h2 + 0.2 and chunks > sliding + 0.1  # sliding excess at most 0.145 over 12 seed choices
