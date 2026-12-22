import copy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from neural_lm import (
    MLPLanguageModel,
    evaluate_bits,
    make_windows,
    one_hot_lookup,
    parameter_count,
    train_lm,
)

torch.set_num_threads(1)


def markov2_source(V=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(V, 0.3), size=(V, V))


def sample_markov2(P, n, seed):
    rng = np.random.default_rng([seed, 1])
    V = P.shape[0]
    out = [int(rng.integers(V)), int(rng.integers(V))]
    u = rng.random(n)
    for i in range(n - 2):
        cdf = np.cumsum(P[out[-2], out[-1]])
        out.append(min(int(np.searchsorted(cdf, u[i] * cdf[-1], side="right")), V - 1))
    return torch.tensor(out, dtype=torch.int64)


def stationary_pairs(P):
    V = P.shape[0]
    T = np.zeros((V * V, V * V))
    for a in range(V):
        for b in range(V):
            T[a * V + b, b * V : b * V + V] = P[a, b]  # (a, b) -> (b, c) with probability P[a, b, c]
    pi = np.full(V * V, 1.0 / (V * V))
    for _ in range(3000):
        pi = pi @ T
    return pi.reshape(V, V)


def conditional_entropies(P):
    """(H(X_t | X_{t-1}), H(X_t | X_{t-2}, X_{t-1})) in bits under the stationary distribution."""
    pi = stationary_pairs(P)
    h2 = float((pi * -(P * np.log2(P)).sum(axis=2)).sum())
    joint = pi[:, :, None] * P  # p(a, b, c)
    pbc = joint.sum(axis=0)
    cond = pbc / pbc.sum(axis=1, keepdims=True)
    h1 = float(-(pbc * np.log2(cond)).sum())
    return h1, h2


class TestWindows:
    def test_hand_example(self):
        x, y = make_windows([3, 1, 4, 1], vocab_size=5, context=2)
        assert x.tolist() == [[5, 5], [5, 3], [3, 1], [1, 4]]
        assert y.tolist() == [3, 1, 4, 1]
        assert x.dtype == torch.int64 and y.dtype == torch.int64

    def test_one_example_per_token_and_contents(self):
        tokens = torch.randint(0, 7, (50,), generator=torch.Generator().manual_seed(0))
        x, y = make_windows(tokens, 7, 4)
        assert x.shape == (50, 4) and torch.equal(y, tokens)
        for t in range(50):
            expected = [7] * max(0, 4 - t) + tokens[max(0, t - 4) : t].tolist()
            assert x[t].tolist() == expected

    def test_context_longer_than_text(self):
        x, _ = make_windows([2, 0], 3, 5)
        assert x.tolist() == [[3, 3, 3, 3, 3], [3, 3, 3, 3, 2]]

    def test_does_not_alias_input(self):
        tokens = torch.tensor([1, 2, 3, 0])
        x, y = make_windows(tokens, 4, 1)
        y[0] = 3
        x[1, 0] = 0
        assert tokens.tolist() == [1, 2, 3, 0]

    def test_context_one_is_previous_token(self):
        x, y = make_windows(torch.tensor([4, 0, 2, 2]), 5, 1)
        assert x[:, 0].tolist() == [5, 4, 0, 2]
        assert y.tolist() == [4, 0, 2, 2]

    def test_invalid(self):
        with pytest.raises(ValueError):
            make_windows([1, 2], 3, 0)
        with pytest.raises(ValueError):
            make_windows([1, 3], 3, 1)
        with pytest.raises(ValueError):
            make_windows([], 3, 1)
        with pytest.raises(ValueError):
            make_windows([0.5, 1.0], 3, 1)


class TestOneHot:
    def test_one_dimensional_ids_and_float32(self):
        w = torch.randn(5, 2)
        out = one_hot_lookup(torch.tensor([4, 4, 0]), w)
        assert out.dtype == torch.float32 and out.shape == (3, 2)
        assert torch.equal(out, w[[4, 4, 0]])

    def test_same_values_as_indexing(self):
        w = torch.randn(9, 4, dtype=torch.float64)
        ids = torch.tensor([[1, 8, 1], [0, 3, 3]])
        out = one_hot_lookup(ids, w)
        assert out.shape == (2, 3, 4) and out.dtype == torch.float64
        assert torch.equal(out, w[ids])

    def test_same_gradient_as_embedding(self):
        w1 = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
        w2 = w1.detach().clone().requires_grad_(True)
        ids = torch.tensor([2, 2, 5, 0, 2])
        g = torch.randn(5, 3, dtype=torch.float64)
        (one_hot_lookup(ids, w1) * g).sum().backward()
        (F.embedding(ids, w2) * g).sum().backward()
        assert torch.allclose(w1.grad, w2.grad)
        assert torch.allclose(w1.grad[2], g[0] + g[1] + g[4])

    def test_is_a_one_hot_matmul(self, monkeypatch):
        calls = []
        real = F.one_hot

        def spy(ids, num_classes=-1):
            calls.append(num_classes)
            return real(ids, num_classes)

        monkeypatch.setattr(torch.nn.functional, "one_hot", spy)
        w = torch.randn(6, 3)
        assert torch.equal(one_hot_lookup(torch.tensor([5, 0]), w), w[[5, 0]])
        assert calls == [6]


class TestModel:
    @pytest.mark.parametrize(("V", "c", "d", "h"), [(5, 1, 3, 3), (256, 8, 32, 32), (13, 4, 6, 6)])
    @pytest.mark.parametrize("tie", [False, True])
    def test_parameter_count_various_sizes(self, V, c, d, h, tie):
        model = MLPLanguageModel(V, c, d, h, tie_weights=tie)
        assert sum(p.numel() for p in model.parameters()) == parameter_count(V, c, d, h, tie)

    @pytest.mark.parametrize("tie", [False, True])
    def test_parameter_count(self, tie):
        model = MLPLanguageModel(11, 3, 8, 8, tie_weights=tie)
        assert sum(p.numel() for p in model.parameters()) == parameter_count(11, 3, 8, 8, tie)

    def test_parameter_count_formula(self):
        assert parameter_count(256, 8, 32, 64, False) == 257 * 32 + 8 * 32 * 64 + 64 + 64 * 256 + 256
        assert parameter_count(256, 8, 32, 32, True) == 257 * 32 + 8 * 32 * 32 + 32 + 256

    def test_module_layout(self):
        model = MLPLanguageModel(10, 2, 4, 6)
        assert model.embed.weight.shape == (11, 4)
        assert model.hidden.weight.shape == (6, 8)
        assert model.head.weight.shape == (10, 6)

    def test_tied_shares_the_embedding_parameter(self):
        model = MLPLanguageModel(10, 2, 4, 4, tie_weights=True)
        names = {name for name, _ in model.named_parameters()}
        assert names == {"embed.weight", "hidden.weight", "hidden.bias", "out_bias"}
        x = torch.tensor([[1, 2], [10, 3]])
        model(x).sum().backward()
        # the output layer touches every real row, the input only rows 1, 2, 3 and the pad
        assert (model.embed.weight.grad[:10].abs().sum(dim=1) > 0).all()

    def test_tied_model_has_no_head_and_untied_has_no_out_bias(self):
        assert not hasattr(MLPLanguageModel(6, 2, 4, 4, tie_weights=True), "head")
        names = {name for name, _ in MLPLanguageModel(6, 2, 4, 4).named_parameters()}
        assert names == {"embed.weight", "hidden.weight", "hidden.bias", "head.weight", "head.bias"}

    def test_positions_are_concatenated_in_order(self):
        torch.manual_seed(2)
        model = MLPLanguageModel(6, 2, 4, 8).double()
        a = model(torch.tensor([[1, 3]]))
        b = model(torch.tensor([[3, 1]]))
        assert not torch.allclose(a, b)

    def test_pad_row_gets_gradient_only_when_used(self):
        model = MLPLanguageModel(6, 3, 4, 8)
        model(torch.tensor([[1, 2, 3]])).sum().backward()
        assert model.embed.weight.grad[6].abs().sum() == 0
        model.zero_grad()
        model(torch.tensor([[6, 6, 3]])).sum().backward()
        assert model.embed.weight.grad[6].abs().sum() > 0

    def test_forward_matches_manual_computation(self):
        torch.manual_seed(0)
        model = MLPLanguageModel(7, 3, 5, 6).double()
        x = torch.tensor([[7, 7, 1], [2, 0, 6]])
        e = model.embed.weight[x].reshape(2, 15)
        h = torch.tanh(e @ model.hidden.weight.T + model.hidden.bias)
        expected = h @ model.head.weight.T + model.head.bias
        assert torch.allclose(model(x), expected)
        assert model(x).shape == (2, 7)

    def test_tied_forward_matches_manual_computation(self):
        torch.manual_seed(1)
        model = MLPLanguageModel(7, 2, 5, 5, tie_weights=True).double()
        with torch.no_grad():
            model.out_bias.copy_(torch.arange(7, dtype=torch.float64) / 10)
        x = torch.tensor([[7, 3], [4, 4]])
        h = torch.tanh(model.hidden(model.embed.weight[x].reshape(2, 10)))
        expected = h @ model.embed.weight[:7].T + model.out_bias
        assert torch.allclose(model(x), expected)

    def test_invalid(self):
        with pytest.raises(ValueError):
            MLPLanguageModel(10, 2, 4, 6, tie_weights=True)
        with pytest.raises(ValueError):
            MLPLanguageModel(10, 0, 4, 6)
        model = MLPLanguageModel(10, 2, 4, 6)
        with pytest.raises(ValueError):
            model(torch.tensor([[1, 2, 3]]))


class TestTraining:
    def data(self, n=3000, seed=0):
        P = markov2_source()
        x, y = make_windows(sample_markov2(P, n, seed), 5, 2)
        return x, y

    def test_matches_reference_loop_bitwise(self):
        x, y = self.data()
        torch.manual_seed(3)
        model = MLPLanguageModel(5, 2, 4, 8)
        ref = copy.deepcopy(model)
        losses = train_lm(model, x, y, steps=20, batch_size=16, lr=1e-2, seed=7)
        g = torch.Generator().manual_seed(7)
        opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.0)
        expected = []
        for _ in range(20):
            idx = torch.randint(0, x.shape[0], (16,), generator=g)
            opt.zero_grad()
            loss = F.cross_entropy(ref(x[idx]), y[idx])
            loss.backward()
            opt.step()
            expected.append(loss.item())
        assert losses == expected
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            assert torch.equal(p, q)

    def test_independent_of_global_rng(self):
        x, y = self.data()
        torch.manual_seed(4)
        a = MLPLanguageModel(5, 2, 4, 8)
        b = copy.deepcopy(a)
        la = train_lm(a, x, y, steps=10, batch_size=8, lr=1e-2, seed=1)
        torch.manual_seed(123)
        torch.rand(5)
        lb = train_lm(b, x, y, steps=10, batch_size=8, lr=1e-2, seed=1)
        assert la == lb

    def test_leaves_the_global_rng_untouched(self):
        x, y = self.data()
        torch.manual_seed(0)
        model = MLPLanguageModel(5, 2, 4, 8)
        state = torch.get_rng_state()
        train_lm(model, x, y, steps=3, batch_size=4, lr=1e-3, seed=9)
        assert torch.equal(torch.get_rng_state(), state)

    def test_returns_one_float_per_step(self):
        x, y = self.data(300)
        losses = train_lm(MLPLanguageModel(5, 2, 4, 8), x, y, steps=7, batch_size=4, lr=1e-3, seed=0)
        assert len(losses) == 7 and all(isinstance(v, float) for v in losses)

    def test_learns_a_deterministic_sequence(self):
        x, y = make_windows(torch.arange(60) % 6, 6, 1)
        torch.manual_seed(0)
        model = MLPLanguageModel(6, 1, 8, 16)
        losses = train_lm(model, x, y, steps=300, batch_size=32, lr=3e-2, seed=0)
        assert losses[-1] < 0.05 < losses[0]
        assert evaluate_bits(model, x[1:], y[1:]) < 0.1

    def test_puts_model_in_train_mode(self):
        x, y = self.data(200)
        model = MLPLanguageModel(5, 2, 4, 8).eval()
        train_lm(model, x, y, steps=1, batch_size=4, lr=1e-3, seed=0)
        assert model.training

    def test_invalid(self):
        x, y = self.data(100)
        model = MLPLanguageModel(5, 2, 4, 8)
        for kwargs in ({"steps": 0}, {"batch_size": 0}, {"lr": 0.0}):
            args = {"steps": 1, "batch_size": 4, "lr": 1e-3, "seed": 0} | kwargs
            with pytest.raises(ValueError):
                train_lm(model, x, y, **args)
        with pytest.raises(ValueError):
            train_lm(model, x, y[:-1], 1, 4, 1e-3, 0)


class TestEvaluation:
    def test_matches_sum_over_examples(self):
        torch.manual_seed(5)
        model = MLPLanguageModel(5, 2, 4, 8)
        x, y = make_windows(torch.randint(0, 5, (101,), generator=torch.Generator().manual_seed(2)), 5, 2)
        with torch.no_grad():
            nats = F.cross_entropy(model(x), y, reduction="sum").item() / 101
        for bs in (1, 7, 4096):
            assert evaluate_bits(model, x, y, batch_size=bs) == pytest.approx(nats / math.log(2), rel=1e-6)

    def test_untrained_tiny_init_is_near_log2_v(self):
        model = MLPLanguageModel(8, 1, 2, 2)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        x, y = make_windows([1, 2, 3, 4], 8, 1)
        assert evaluate_bits(model, x, y) == pytest.approx(3.0)

    def test_returns_float_and_leaves_parameters_unchanged(self):
        model = MLPLanguageModel(5, 2, 4, 8)
        before = [p.detach().clone() for p in model.parameters()]
        bits = evaluate_bits(model, *make_windows([1, 2, 3, 4], 5, 2))
        assert isinstance(bits, float)
        assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before, strict=True))

    def test_restores_mode_and_leaves_grads_empty(self):
        model = MLPLanguageModel(5, 2, 4, 8)
        x, y = make_windows([1, 2, 3], 5, 2)
        model.train()
        evaluate_bits(model, x, y)
        assert model.training
        model.eval()
        evaluate_bits(model, x, y)
        assert not model.training
        assert all(p.grad is None for p in model.parameters())

    def test_forward_runs_in_eval_mode_without_grad(self):
        seen = []

        class Probe(MLPLanguageModel):
            def forward(self, x):
                seen.append((self.training, torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
                return super().forward(x)

        model = Probe(5, 2, 4, 8).train()
        x, y = make_windows([1, 2, 3, 4, 0], 5, 2)
        evaluate_bits(model, x, y, batch_size=2)
        assert len(seen) == 3
        assert all(state == (False, True, False) for state in seen)
        assert model.training

    def test_restores_mode_on_error(self):
        class Broken(MLPLanguageModel):
            def forward(self, x):
                raise RuntimeError("boom in forward")

        model = Broken(5, 2, 4, 8).train()
        x, y = make_windows([1, 2, 3], 5, 2)
        with pytest.raises(RuntimeError, match="boom"):
            evaluate_bits(model, x, y)
        assert model.training

    def test_invalid(self):
        model = MLPLanguageModel(5, 2, 4, 8)
        x, y = make_windows([1, 2, 3], 5, 2)
        with pytest.raises(ValueError):
            evaluate_bits(model, x[:0], y[:0])
        with pytest.raises(ValueError):
            evaluate_bits(model, x, y[:-1])
        with pytest.raises(ValueError):
            evaluate_bits(model, x, y, batch_size=0)


class TestLearning:
    def test_context_two_reaches_entropy_rate_context_one_cannot(self):
        P = markov2_source()
        h1, h2 = conditional_entropies(P)
        train = sample_markov2(P, 20000, seed=1)
        valid = sample_markov2(P, 5000, seed=2)
        bits = {}
        for context in (1, 2):
            torch.manual_seed(0)
            model = MLPLanguageModel(5, context, 8, 32)
            x, y = make_windows(train, 5, context)
            train_lm(model, x, y, steps=600, batch_size=128, lr=1e-2, seed=0)
            bits[context] = evaluate_bits(model, *make_windows(valid, 5, context))
        assert h2 < h1 - 0.5
        assert bits[2] < h2 + 0.1  # a small optimisation gap remains after 600 steps
        assert bits[1] > h1 - 0.03  # no model with one token of context can beat H(X_t | X_t-1)
        assert bits[2] < bits[1] - 0.5

    def test_tied_model_learns_too(self):
        P = markov2_source(seed=3)
        _, h2 = conditional_entropies(P)
        x, y = make_windows(sample_markov2(P, 20000, seed=4), 5, 2)
        xv, yv = make_windows(sample_markov2(P, 5000, seed=5), 5, 2)
        torch.manual_seed(1)
        model = MLPLanguageModel(5, 2, 16, 16, tie_weights=True)
        losses = train_lm(model, x, y, steps=600, batch_size=128, lr=1e-2, seed=1)
        assert np.mean(losses[-50:]) < np.mean(losses[:50])
        assert evaluate_bits(model, xv, yv) < h2 + 0.1
