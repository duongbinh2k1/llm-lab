import copy

import pytest
import torch
import torch.nn.functional as F
from modules import (
    ActivationStats,
    DecaySplit,
    StateDictReport,
    TinyLM,
    activation_stats,
    count_parameters,
    decay_groups,
    split_decay,
    state_dict_report,
)
from torch import nn

V, D, H, L = 11, 8, 16, 6
PARAM_NAMES = [
    "embed.weight",
    "pos.weight",
    "norm.weight",
    "norm.bias",
    "fc1.weight",
    "fc1.bias",
    "fc2.weight",
    "fc2.bias",
]


def make_model(seed=0):
    torch.manual_seed(seed)
    return TinyLM(V, D, H, L).double()


def ids(batch=3, seq=5, seed=1):
    return torch.randint(0, V, (batch, seq), generator=torch.Generator().manual_seed(seed))


def reference_forward(state, tokens):
    """Independent forward pass from the raw tensors of a state_dict."""
    seq = tokens.shape[1]
    x = state["embed.weight"][tokens] + state["pos.weight"][:seq]
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, correction=0, keepdim=True)
    normed = (x - mu) / torch.sqrt(var + 1e-5) * state["norm.weight"] + state["norm.bias"]
    hidden = F.gelu(normed @ state["fc1.weight"].T + state["fc1.bias"])
    h = x + hidden @ state["fc2.weight"].T + state["fc2.bias"]
    return h @ state["embed.weight"].T


class TestTinyLMStructure:
    def test_submodules_have_the_specified_types_and_shapes(self):
        model = make_model()
        assert isinstance(model.embed, nn.Embedding) and model.embed.weight.shape == (V, D)
        assert isinstance(model.pos, nn.Embedding) and model.pos.weight.shape == (L, D)
        assert isinstance(model.norm, nn.LayerNorm) and model.norm.weight.shape == (D,)
        assert isinstance(model.fc1, nn.Linear) and model.fc1.weight.shape == (H, D)
        assert isinstance(model.fc2, nn.Linear) and model.fc2.weight.shape == (D, H)
        assert isinstance(model.lm_head, nn.Linear) and model.lm_head.bias is None

    def test_parameter_names_in_registration_order(self):
        assert [name for name, _ in make_model().named_parameters()] == PARAM_NAMES

    def test_head_is_tied_to_the_embedding(self):
        model = make_model()
        assert model.lm_head.weight is model.embed.weight
        with torch.no_grad():
            model.embed.weight[0, 0] = 123.0
        assert model.lm_head.weight[0, 0].item() == 123.0

    def test_tied_weight_keeps_the_embedding_init(self):
        # nn.Embedding initialises N(0, 1); nn.Linear(8, 11) would give std 1/sqrt(3 * 8) ~ 0.2
        std = make_model().embed.weight.std().item()
        assert 0.7 < std < 1.3

    def test_state_dict_has_both_tied_names_and_no_positions(self):
        state = make_model().state_dict()
        assert list(state) == [*PARAM_NAMES[:2], *PARAM_NAMES[2:], "lm_head.weight"]
        assert state["lm_head.weight"].data_ptr() == state["embed.weight"].data_ptr()
        assert "positions" not in state

    def test_positions_is_a_buffer_not_a_parameter(self):
        model = make_model()
        buffers = dict(model.named_buffers())
        assert set(buffers) == {"positions"}
        assert torch.equal(buffers["positions"], torch.arange(L))
        assert buffers["positions"].dtype == torch.int64

    def test_double_converts_parameters_but_not_the_integer_buffer(self):
        model = make_model()
        assert all(p.dtype == torch.float64 for p in model.parameters())
        assert model.positions.dtype == torch.int64

    @pytest.mark.parametrize("sizes", [(0, 4, 4, 4), (4, 0, 4, 4), (4, 4, 0, 4), (4, 4, 4, 0)])
    def test_rejects_non_positive_sizes(self, sizes):
        with pytest.raises(ValueError):
            TinyLM(*sizes)


class TestTinyLMForward:
    def test_matches_an_independent_forward(self):
        model = make_model()
        tokens = ids()
        got = model(tokens)
        assert got.shape == (3, 5, V)
        torch.testing.assert_close(got, reference_forward(model.state_dict(), tokens), rtol=1e-12, atol=1e-12)

    def test_accepts_full_length_and_rejects_longer(self):
        model = make_model()
        assert model(ids(seq=L)).shape == (3, L, V)
        with pytest.raises(ValueError):
            model(ids(seq=L + 1))

    def test_positions_matter(self):
        model = make_model()
        tokens = torch.full((1, 4), 3)
        out = model(tokens)
        assert not torch.allclose(out[0, 0], out[0, 1])

    def test_load_state_dict_round_trip(self):
        a, b = make_model(0), make_model(1)
        tokens = ids()
        assert not torch.allclose(a(tokens), b(tokens))
        b.load_state_dict(a.state_dict())
        torch.testing.assert_close(b(tokens), a(tokens), rtol=0, atol=0)
        assert b.lm_head.weight is b.embed.weight

    def test_gradient_of_tied_weight_sums_both_uses(self):
        model = make_model()
        tokens = ids()
        model(tokens).sum().backward()
        state = {k: v.detach().clone().requires_grad_(True) for k, v in model.state_dict().items()}
        reference_forward(state, tokens).sum().backward()
        torch.testing.assert_close(model.embed.weight.grad, state["embed.weight"].grad, rtol=1e-10, atol=1e-12)


class TestCountParameters:
    def test_counts_tied_weight_once(self):
        expected = V * D + L * D + 2 * D + (H * D + H) + (D * H + D)
        assert count_parameters(make_model()) == expected

    def test_trainable_only_skips_frozen(self):
        model = make_model()
        model.embed.weight.requires_grad_(False)
        total = count_parameters(make_model())
        assert count_parameters(model, trainable_only=True) == total - V * D
        assert count_parameters(model) == total

    def test_buffers_are_not_counted(self):
        bn = nn.BatchNorm1d(4)
        assert count_parameters(bn) == 8

    def test_plain_sequential(self):
        net = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 2, bias=False))
        assert count_parameters(net) == 3 * 5 + 5 + 10


class TestDecay:
    def test_split_by_dimension(self):
        split = split_decay(make_model())
        assert isinstance(split, DecaySplit)
        assert split.decay == ("embed.weight", "pos.weight", "fc1.weight", "fc2.weight")
        assert split.no_decay == ("norm.weight", "norm.bias", "fc1.bias", "fc2.bias")

    def test_frozen_parameters_are_excluded(self):
        model = make_model()
        model.pos.weight.requires_grad_(False)
        model.norm.bias.requires_grad_(False)
        split = split_decay(model)
        assert "pos.weight" not in split.decay and "norm.bias" not in split.no_decay

    def test_groups_hold_the_parameter_objects(self):
        model = make_model()
        groups = decay_groups(model, 0.1)
        assert [g["weight_decay"] for g in groups] == [0.1, 0.0]
        assert [id(p) for p in groups[0]["params"]] == [
            id(model.embed.weight),
            id(model.pos.weight),
            id(model.fc1.weight),
            id(model.fc2.weight),
        ]
        assert [id(p) for p in groups[1]["params"]] == [
            id(model.norm.weight),
            id(model.norm.bias),
            id(model.fc1.bias),
            id(model.fc2.bias),
        ]

    def test_groups_cover_every_trainable_parameter_once(self):
        model = make_model()
        groups = decay_groups(model, 0.1)
        ids_ = [id(p) for g in groups for p in g["params"]]
        assert len(ids_) == len(set(ids_)) == len(list(model.parameters()))

    def test_groups_skip_frozen_parameters(self):
        model = make_model()
        model.pos.weight.requires_grad_(False)
        model.norm.bias.requires_grad_(False)
        groups = decay_groups(model, 0.1)
        got = [id(p) for g in groups for p in g["params"]]
        assert id(model.pos.weight) not in got and id(model.norm.bias) not in got
        assert len(got) == len(PARAM_NAMES) - 2

    def test_adamw_decays_only_the_first_group(self):
        model = make_model()
        before = copy.deepcopy(model.state_dict())
        opt = torch.optim.AdamW(decay_groups(model, 0.5), lr=0.1)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        after = model.state_dict()
        torch.testing.assert_close(after["fc1.weight"], before["fc1.weight"] * (1 - 0.1 * 0.5))
        torch.testing.assert_close(after["fc1.bias"], before["fc1.bias"])
        torch.testing.assert_close(after["norm.weight"], before["norm.weight"])

    def test_rejects_negative_weight_decay(self):
        with pytest.raises(ValueError):
            decay_groups(make_model(), -0.1)


class BoomError(Exception):
    pass


class Boom(nn.Module):
    def forward(self, x):
        raise BoomError("boom")


class Twice(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4).double()

    def forward(self, x):
        return self.lin(self.lin(x))


class TestActivationStats:
    def test_linear_outputs_by_name(self):
        model = make_model()
        tokens = ids()
        stats = activation_stats(model, tokens)
        assert set(stats) == {"fc1", "fc2", "lm_head"}
        assert all(isinstance(s, ActivationStats) for s in stats.values())
        logits = model(tokens).detach()
        assert stats["lm_head"].mean == pytest.approx(logits.mean().item(), rel=1e-12)
        assert stats["lm_head"].std == pytest.approx(logits.std(correction=0).item(), rel=1e-12)
        assert stats["lm_head"].absmax == pytest.approx(logits.abs().max().item(), rel=1e-12)

    def test_other_module_types_and_root(self):
        model = make_model()
        stats = activation_stats(model, ids(), (nn.LayerNorm, TinyLM))
        assert set(stats) == {"norm", ""}
        assert stats["norm"].mean == pytest.approx(0.0, abs=1e-12)

    def test_layernorm_output_has_unit_std_at_init(self):
        stats = activation_stats(make_model(), ids(), (nn.LayerNorm,))
        assert stats["norm"].std == pytest.approx(1.0, abs=1e-3)

    def test_last_call_wins(self):
        torch.manual_seed(0)
        model = Twice()
        x = torch.randn(2, 4, dtype=torch.float64)
        stats = activation_stats(model, x)
        out = model(x).detach()
        assert stats["lin"].mean == pytest.approx(out.mean().item(), rel=1e-12)

    @pytest.mark.parametrize("training", [True, False])
    def test_hooks_removed_and_mode_kept(self, training):
        model = make_model()
        model.train(training)
        activation_stats(model, ids())
        assert all(not m._forward_hooks for m in model.modules())
        assert all(m.training == training for m in model.modules())

    def test_hooks_removed_when_forward_raises(self):
        model = nn.Sequential(nn.Linear(4, 4), Boom())
        with pytest.raises(BoomError):
            activation_stats(model, torch.randn(2, 4))
        assert all(not m._forward_hooks for m in model.modules())

    def test_runs_without_building_a_graph(self):
        model = make_model()
        seen = []
        model.fc1.register_forward_hook(lambda m, a, out: seen.append(out.requires_grad))
        activation_stats(model, ids())
        assert seen == [False]

    def test_statistics_are_computed_in_float64(self):
        x = torch.tensor([[2.0**24, 1.0, 1.0, 1.0]], dtype=torch.float32)
        stats = activation_stats(nn.Sequential(nn.Identity()), x, (nn.Identity,))
        assert stats["0"].mean == 4194304.75
        assert stats["0"].absmax == 2.0**24


class TestStateDictReport:
    def test_clean_match(self):
        model = make_model()
        assert state_dict_report(model, model.state_dict()) == StateDictReport((), (), ())

    def test_missing_unexpected_and_shape(self):
        model = make_model()
        state = dict(model.state_dict())
        del state["fc2.bias"], state["lm_head.weight"]
        state["fc3.weight"] = torch.zeros(2, 2)
        state["positions"] = torch.arange(L)
        state["fc1.weight"] = torch.zeros(H + 1, D)
        got = state_dict_report(model, state)
        assert got.missing == ("fc2.bias", "lm_head.weight")
        assert got.unexpected == ("fc3.weight", "positions")
        assert got.shape_mismatch == ("fc1.weight",)

    def test_transposed_weight_is_a_shape_mismatch(self):
        model = make_model()
        state = dict(model.state_dict())
        state["fc2.weight"] = state["fc2.weight"].T
        assert state_dict_report(model, state).shape_mismatch == ("fc2.weight",)

    def test_agrees_with_load_state_dict_non_strict(self):
        model = make_model()
        state = dict(model.state_dict())
        del state["norm.bias"]
        state["extra"] = torch.zeros(1)
        result = make_model().load_state_dict(state, strict=False)
        got = state_dict_report(model, state)
        assert got.missing == tuple(sorted(result.missing_keys))
        assert got.unexpected == tuple(sorted(result.unexpected_keys))

    def test_does_not_modify_model_or_input(self):
        model = make_model()
        before = copy.deepcopy(model.state_dict())
        state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        keys = list(state)
        state_dict_report(model, state)
        assert list(state) == keys
        for k, v in model.state_dict().items():
            assert torch.equal(v, before[k])
