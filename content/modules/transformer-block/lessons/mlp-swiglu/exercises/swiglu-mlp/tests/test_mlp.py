import pytest
import torch
import torch.nn.functional as F
from mlp import (
    FusedSwiGLUMLP,
    LayerFlops,
    LayerParams,
    SwiGLUMLP,
    fuse_gate_up,
    layer_flops_per_token,
    layer_param_counts,
    llama_ffn_dim,
    mlp_flop_fraction,
    split_gate_up,
)
from torch.utils.flop_counter import FlopCounterMode

D, FF = 16, 40

LLAMA3_8B = {
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
}
LLAMA2_7B = {"hidden_size": 4096, "intermediate_size": 11008, "num_attention_heads": 32}
QWEN25_7B = {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "attention_bias": True,
}


def make_mlp(seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    return SwiGLUMLP(D, FF).to(dtype)


def inputs(seed=1, shape=(3, 5, D), dtype=torch.float64):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def counted_flops(fn, *args):
    with FlopCounterMode(display=False) as counter:
        fn(*args)
    return counter.get_total_flops()


class TestFfnDim:
    def test_llama2_7b(self):
        assert llama_ffn_dim(4096, 256) == 11008

    def test_llama3_8b(self):
        assert llama_ffn_dim(4096, 1024, 1.3) == 14336

    def test_llama3_70b(self):
        assert llama_ffn_dim(8192, 4096, 1.3) == 28672

    def test_truncation_happens_before_the_multiplier(self):
        # int(8 * 100 / 3) = 266; int(1.5 * 266) = 399; rounding 400.0 directly would give a different path
        assert llama_ffn_dim(100, 1, 1.5) == 399

    def test_rounds_up_not_to_nearest(self):
        assert llama_ffn_dim(48, 100) == 200  # int(128) -> 200, nearest multiple would be 100

    @pytest.mark.parametrize("args", [(0, 256, None), (4096, 0, None), (4096, 256, 0.0)])
    def test_errors(self, args):
        with pytest.raises(ValueError):
            llama_ffn_dim(*args)


class TestSwiGLU:
    def test_parameter_names_and_shapes(self):
        shapes = {name: tuple(p.shape) for name, p in make_mlp().named_parameters()}
        assert list(shapes) == ["gate_proj.weight", "up_proj.weight", "down_proj.weight"]
        assert shapes == {"gate_proj.weight": (FF, D), "up_proj.weight": (FF, D), "down_proj.weight": (D, FF)}
        assert make_mlp()(inputs()).shape == (3, 5, D)

    def test_forward_matches_an_independent_formula(self):
        mlp, x = make_mlp(), inputs()
        g, u, w = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
        a = x @ g.T
        expected = (a / (1 + torch.exp(-a)) * (x @ u.T)) @ w.T
        assert torch.allclose(mlp(x), expected, rtol=1e-12, atol=1e-12)

    def test_tokens_are_processed_independently(self):
        mlp, x = make_mlp(), inputs(shape=(6, D))
        full = mlp(x)
        assert torch.allclose(mlp(x[2:3]), full[2:3], rtol=1e-12, atol=1e-12)

    def test_gate_and_up_are_not_interchangeable(self):
        mlp, x = make_mlp(), inputs()
        swapped = mlp.down_proj(F.silu(mlp.up_proj(x)) * mlp.gate_proj(x))
        assert not torch.allclose(mlp(x), swapped)

    def test_gradients_reach_all_three_weights(self):
        mlp = make_mlp()
        mlp(inputs()).square().sum().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in mlp.parameters())


class TestFusedGateUp:
    def test_fused_layout(self):
        fused = FusedSwiGLUMLP(D, FF)
        assert [n for n, _ in fused.named_parameters()] == ["gate_up_proj.weight", "down_proj.weight"]
        assert tuple(fused.gate_up_proj.weight.shape) == (2 * FF, D)
        assert fused(inputs(dtype=torch.float32)).shape == (3, 5, D)

    def test_fused_forward_uses_gate_then_up(self):
        torch.manual_seed(3)
        fused = FusedSwiGLUMLP(D, FF).double()
        x = inputs()
        w = fused.gate_up_proj.weight
        expected = fused.down_proj(F.silu(x @ w[:FF].T) * (x @ w[FF:].T))
        assert torch.allclose(fused(x), expected, rtol=1e-12, atol=1e-12)

    def test_fuse_keeps_the_function(self):
        mlp, x = make_mlp(), inputs()
        assert torch.allclose(fuse_gate_up(mlp)(x), mlp(x), rtol=1e-12, atol=1e-13)

    def test_fuse_weight_is_the_concatenation(self):
        mlp = make_mlp()
        fused = fuse_gate_up(mlp)
        expected = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])
        assert torch.equal(fused.gate_up_proj.weight, expected)
        assert torch.equal(fused.down_proj.weight, mlp.down_proj.weight)

    def test_fuse_keeps_dtype_and_copies(self):
        mlp = make_mlp(dtype=torch.float32)
        before = {k: v.clone() for k, v in mlp.state_dict().items()}
        fused = fuse_gate_up(mlp)
        assert fused.gate_up_proj.weight.dtype == torch.float32
        with torch.no_grad():
            fused.down_proj.weight.zero_()
            fused.gate_up_proj.weight.zero_()
        assert all(torch.equal(before[k], v) for k, v in mlp.state_dict().items())

    def test_round_trip_is_exact(self):
        mlp = make_mlp(seed=4)
        back = split_gate_up(fuse_gate_up(mlp))
        assert isinstance(back, SwiGLUMLP)
        assert all(
            torch.equal(a, b) for a, b in zip(mlp.state_dict().values(), back.state_dict().values(), strict=True)
        )

    def test_split_keeps_dtype_and_shares_no_storage(self):
        torch.manual_seed(5)
        fused = FusedSwiGLUMLP(D, FF).double()
        before = {k: v.clone() for k, v in fused.state_dict().items()}
        mlp = split_gate_up(fused)
        assert all(p.dtype == torch.float64 for p in mlp.parameters())
        with torch.no_grad():
            for p in mlp.parameters():
                p.zero_()
        assert all(torch.equal(before[k], v) for k, v in fused.state_dict().items())

    def test_same_flops_fewer_matmuls(self):
        mlp, x = make_mlp(), inputs(shape=(7, D))
        fused = fuse_gate_up(mlp)
        assert counted_flops(fused, x) == counted_flops(mlp, x) == 2 * 7 * 3 * D * FF


class TestLayerParams:
    def test_llama3_8b(self):
        got = layer_param_counts(LLAMA3_8B)
        assert got == LayerParams(attention=41_943_040, mlp=176_160_768, norms=8192, total=218_112_000)

    def test_llama2_7b_defaults_to_mha(self):
        got = layer_param_counts(LLAMA2_7B)
        assert got.attention == 4 * 4096**2 and got.total == 202_383_360

    def test_qwen25_7b_with_qkv_bias(self):
        got = layer_param_counts(QWEN25_7B)
        assert got.attention == 29_364_736 and got.mlp == 203_685_888

    def test_explicit_head_dim(self):
        cfg = {"hidden_size": 5120, "intermediate_size": 14336, "num_attention_heads": 32, "num_key_value_heads": 8}
        got = layer_param_counts({**cfg, "head_dim": 128})
        assert got.attention == 2 * 5120 * 32 * 128 + 2 * 5120 * 8 * 128
        flops = layer_flops_per_token({**cfg, "head_dim": 128}, 1000)
        assert flops.attn_core == 4 * 1000 * 32 * 128
        assert flops.attn_proj == 2 * got.attention

    def test_matches_instantiated_modules(self):
        d, heads, kv, hd, ff = 24, 4, 2, 6, 40
        mods = [
            torch.nn.Linear(d, heads * hd, bias=True),
            torch.nn.Linear(d, kv * hd, bias=True),
            torch.nn.Linear(d, kv * hd, bias=True),
            torch.nn.Linear(heads * hd, d, bias=False),
        ]
        attention = sum(p.numel() for m in mods for p in m.parameters())
        cfg = {"hidden_size": d, "intermediate_size": ff, "num_attention_heads": heads, "num_key_value_heads": kv}
        got = layer_param_counts({**cfg, "attention_bias": True})
        assert got.attention == attention
        assert got.mlp == sum(p.numel() for p in SwiGLUMLP(d, ff).parameters())

    def test_config_not_modified(self):
        cfg = dict(QWEN25_7B)
        layer_param_counts(cfg)
        layer_flops_per_token(cfg, 10)
        assert cfg == QWEN25_7B

    @pytest.mark.parametrize("key", ["intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim"])
    def test_errors(self, key):
        with pytest.raises(ValueError):
            layer_param_counts({**LLAMA3_8B, key: 0})


class TestLayerFlops:
    def test_llama3_8b_at_8192(self):
        got = layer_flops_per_token(LLAMA3_8B, 8192)
        assert got == LayerFlops(attn_proj=83_886_080, attn_core=134_217_728, mlp=352_321_536, total=570_425_344)

    def test_biases_are_not_counted(self):
        assert layer_flops_per_token(QWEN25_7B, 1).attn_proj == 2 * 29_364_736 - 2 * (3584 + 2 * 512)

    def test_mlp_matches_the_flop_counter(self):
        mlp, x = make_mlp(), inputs(shape=(1, D))
        cfg = {"hidden_size": D, "intermediate_size": FF, "num_attention_heads": 4}
        assert layer_flops_per_token(cfg, 1).mlp == counted_flops(mlp, x)

    def test_attention_core_matches_the_flop_counter_for_a_decode_step(self):
        heads, hd, n_ctx = 4, 8, 37
        q = torch.randn(1, heads, 1, hd)
        k = torch.randn(1, heads, n_ctx, hd)
        v = torch.randn(1, heads, n_ctx, hd)
        cfg = {"hidden_size": heads * hd, "intermediate_size": 8, "num_attention_heads": heads}
        assert layer_flops_per_token(cfg, n_ctx).attn_core == counted_flops(F.scaled_dot_product_attention, q, k, v)

    def test_mlp_share_shrinks_with_context(self):
        shares = [mlp_flop_fraction(LLAMA3_8B, n) for n in (1024, 8192, 32768, 131072)]
        assert shares == sorted(shares, reverse=True)
        assert shares[0] == pytest.approx(0.778, abs=1e-3)
        assert shares[-1] == pytest.approx(0.136, abs=1e-3)

    def test_crossover_where_attention_core_equals_mlp(self):
        flops = layer_flops_per_token(LLAMA3_8B, 21504)
        assert flops.attn_core == flops.mlp

    def test_errors(self):
        with pytest.raises(ValueError):
            layer_flops_per_token(LLAMA3_8B, 0)
