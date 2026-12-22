import math

import pytest
import torch
import torch.nn.functional as F
from norms import (
    AddNormResult,
    RMSNorm,
    fused_add_rms_norm,
    gemma_rms_norm,
    layer_norm,
    norm_param_count,
    norm_traffic_bytes,
    rms_norm,
    sequential_mean_square,
)

D = 64
BF16 = torch.bfloat16


def gen(seed):
    return torch.Generator().manual_seed(seed)


def activations(seed=0, rows=16, d=D, scale=3.0, dtype=BF16):
    return (scale * torch.randn(rows, d, generator=gen(seed))).to(dtype)


def gains(seed=1, d=D, dtype=BF16):
    return (1 + 0.2 * torch.randn(d, generator=gen(seed))).to(dtype)


def hf_llama_rmsnorm(x, w, eps):
    """Hugging Face LlamaRMSNorm.forward, copied."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return w * h.to(input_dtype)


def hf_gemma_rmsnorm(x, w, eps):
    """Hugging Face GemmaRMSNorm.forward, copied."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = h * (1.0 + w.float())
    return h.to(input_dtype)


class TestRmsNorm:
    def test_bitwise_equal_to_hf_llama_in_bf16(self):
        x, w = activations(), gains()
        got = rms_norm(x, w, 1e-5)
        assert got.dtype == BF16
        assert torch.equal(got, hf_llama_rmsnorm(x, w, 1e-5))

    def test_bitwise_equal_to_hf_llama_in_fp16_with_eps_1e6(self):
        x, w = activations(dtype=torch.float16), gains(dtype=torch.float16)
        assert torch.equal(rms_norm(x, w, 1e-6), hf_llama_rmsnorm(x, w, 1e-6))

    def test_float64_matches_the_formula(self):
        x = torch.randn(5, 7, D, generator=gen(3), dtype=torch.float64)
        w = torch.rand(D, generator=gen(4), dtype=torch.float64)
        expected = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-5) * w
        got = rms_norm(x, w, 1e-5)
        assert got.dtype == torch.float64
        assert torch.allclose(got, expected, rtol=1e-13, atol=0)

    def test_cast_happens_before_the_weight_product(self):
        x, w = activations(seed=7), gains(seed=8)
        multiplied_in_fp32 = hf_gemma_rmsnorm(x, (w.float() - 1).to(BF16), 1e-5)
        got = rms_norm(x, w, 1e-5)
        assert torch.equal(got, hf_llama_rmsnorm(x, w, 1e-5))
        assert not torch.equal(got, multiplied_in_fp32)

    def test_eps_is_added_inside_the_root(self):
        x = torch.zeros(1, D, dtype=torch.float64)
        x[0, 0] = 1e-4
        w = torch.ones(D, dtype=torch.float64)
        got = rms_norm(x, w, 1e-6)
        assert got[0, 0].item() == pytest.approx(1e-4 / math.sqrt(1e-8 / D + 1e-6), rel=1e-12)

    def test_inputs_not_modified(self):
        x, w = activations(), gains()
        x0, w0 = x.clone(), w.clone()
        rms_norm(x, w)
        assert torch.equal(x, x0) and torch.equal(w, w0)

    @pytest.mark.parametrize("bad", ["shape", "eps"])
    def test_errors(self, bad):
        x, w = activations(), gains()
        with pytest.raises(ValueError):
            if bad == "shape":
                rms_norm(x, gains(d=D + 1))
            else:
                rms_norm(x, w, 0.0)


class TestGemmaRmsNorm:
    def test_bitwise_equal_to_hf_gemma_in_bf16(self):
        x, w = activations(seed=11), (0.1 * torch.randn(D, generator=gen(12))).to(BF16)
        assert torch.equal(gemma_rms_norm(x, w, 1e-6), hf_gemma_rmsnorm(x, w, 1e-6))

    def test_zero_weight_is_the_identity_gain(self):
        x = torch.randn(3, D, generator=gen(13), dtype=torch.float64)
        expected = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6)
        assert torch.allclose(gemma_rms_norm(x, torch.zeros(D, dtype=torch.float64)), expected, rtol=1e-13)

    def test_single_rounding_is_within_half_an_ulp(self):
        x = activations(seed=14, rows=64)
        w = (0.2 * torch.randn(D, generator=gen(15))).to(BF16)
        exact = x.double() * torch.rsqrt(x.double().pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w.double())
        got = gemma_rms_norm(x, w, 1e-6).double()
        spacing = torch.pow(2.0, torch.floor(torch.log2(exact.abs())) - 7)
        # slack 1e-6 relative: far above the FP32 error of the normalisation, far below half a BF16 spacing
        assert ((got - exact).abs() <= 0.5 * spacing + 1e-6 * exact.abs()).all()

    def test_errors(self):
        with pytest.raises(ValueError):
            gemma_rms_norm(activations(), gains(d=3))
        with pytest.raises(ValueError):
            gemma_rms_norm(activations(), gains(), eps=-1.0)


class TestLayerNorm:
    def test_float64_matches_torch(self):
        x = torch.randn(6, D, generator=gen(17), dtype=torch.float64) * 5 + 2
        w = torch.rand(D, generator=gen(18), dtype=torch.float64)
        b = torch.randn(D, generator=gen(19), dtype=torch.float64)
        assert torch.allclose(layer_norm(x, w, b, 1e-5), F.layer_norm(x, (D,), w, b, 1e-5), rtol=1e-12, atol=1e-12)

    def test_bf16_equals_float32_compute_then_one_cast(self):
        x, w = activations(seed=20), gains(seed=21)
        b = (0.1 * torch.randn(D, generator=gen(22))).to(BF16)
        h = x.float()
        c = h - h.mean(-1, keepdim=True)
        expected = (c / torch.sqrt((c * c).mean(-1, keepdim=True) + 1e-5) * w.float() + b.float()).to(BF16)
        got = layer_norm(x, w, b, 1e-5)
        assert got.dtype == BF16
        assert (got.float() - expected.float()).abs().max() <= 2**-6 * expected.float().abs().max()
        assert (got == expected).double().mean() > 0.99

    def test_two_pass_variance_survives_a_large_mean(self):
        base = torch.randn(4, D, generator=gen(23), dtype=torch.float64)
        x = (base + 3000.0).float()
        ones, zeros = torch.ones(D), torch.zeros(D)
        reference = F.layer_norm(x.double(), (D,), eps=1e-5)
        assert torch.allclose(layer_norm(x, ones, zeros, 1e-5).double(), reference, atol=2e-3)

    def test_shift_and_scale_invariance(self):
        x = torch.randn(3, D, generator=gen(24), dtype=torch.float64)
        w, b = torch.ones(D, dtype=torch.float64), torch.zeros(D, dtype=torch.float64)
        assert torch.allclose(layer_norm(x, w, b, 1e-12), layer_norm(7 * x - 4, w, b, 1e-12), atol=1e-9)

    def test_errors(self):
        x, w = activations(), gains()
        with pytest.raises(ValueError):
            layer_norm(x, w, gains(d=D - 1))
        with pytest.raises(ValueError):
            layer_norm(x, w, w, eps=0.0)


class TestFusedAddRmsNorm:
    def setup_method(self):
        self.x = activations(seed=25, rows=32, scale=0.5)
        self.r = activations(seed=26, rows=32, scale=4.0)
        self.w = gains(seed=27)

    def test_residual_is_the_rounded_float32_sum(self):
        out = fused_add_rms_norm(self.x, self.r, self.w)
        assert isinstance(out, AddNormResult)
        assert out.normed.dtype == BF16 and out.residual.dtype == BF16
        assert torch.equal(out.residual, (self.x.float() + self.r.float()).to(BF16))

    def test_norm_is_taken_from_the_float32_sum(self):
        s = self.x.float() + self.r.float()
        expected = self.w * (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-5)).to(BF16)
        assert torch.equal(fused_add_rms_norm(self.x, self.r, self.w).normed, expected)

    def test_differs_from_unfused_in_bf16_but_not_in_float64(self):
        unfused = hf_llama_rmsnorm(self.x + self.r, self.w, 1e-5)
        assert not torch.equal(fused_add_rms_norm(self.x, self.r, self.w).normed, unfused)
        x64, r64, w64 = self.x.double(), self.r.double(), self.w.double()
        fused64 = fused_add_rms_norm(x64, r64, w64)
        assert torch.allclose(fused64.normed, rms_norm(x64 + r64, w64), rtol=1e-13, atol=0)

    def test_inputs_not_modified(self):
        x0, r0 = self.x.clone(), self.r.clone()
        fused_add_rms_norm(self.x, self.r, self.w)
        assert torch.equal(self.x, x0) and torch.equal(self.r, r0)

    def test_errors(self):
        with pytest.raises(ValueError):
            fused_add_rms_norm(self.x, self.r.float(), self.w)
        with pytest.raises(ValueError):
            fused_add_rms_norm(self.x, self.r[:3], self.w)
        with pytest.raises(ValueError):
            fused_add_rms_norm(self.x, self.r, self.w, eps=0.0)


class TestSequentialMeanSquare:
    X = torch.randn(4096, generator=torch.Generator().manual_seed(0), dtype=torch.float64).to(BF16)

    def test_float64_accumulation_is_exact_here(self):
        assert sequential_mean_square(self.X, torch.float64) == float((self.X.double() ** 2).mean())

    def test_bf16_loses_half_of_the_sum(self):
        # above 256 the BF16 spacing is 2, in [1024, 2048) it is 8: most squares are rounded away (0.5, not 0.99)
        assert sequential_mean_square(self.X, BF16) == 0.5

    def test_matches_an_independent_left_to_right_loop(self):
        x = torch.randn(300, generator=gen(28)).to(torch.float16)
        total = torch.zeros((), dtype=torch.float16)
        for v in x.tolist():
            sq = torch.tensor(v, dtype=torch.float16) * torch.tensor(v, dtype=torch.float16)
            total = (total + sq).to(torch.float16)
        assert sequential_mean_square(x, torch.float16) == float(total) / 300

    def test_order_matters_in_bf16(self):
        # 16**2 = 256 first: the spacing at 256 is 2 and every later 0.0625 is rounded away
        x = torch.tensor([16.0] + [0.25] * 256).to(BF16)
        assert sequential_mean_square(x, BF16) == 256 / 257
        assert sequential_mean_square(x.flip(0), BF16) == 272 / 257

    def test_errors(self):
        with pytest.raises(ValueError):
            sequential_mean_square(torch.ones(2, 2), torch.float32)
        with pytest.raises(ValueError):
            sequential_mean_square(torch.ones(0), torch.float32)
        with pytest.raises(ValueError):
            sequential_mean_square(torch.ones(3), torch.int32)


LLAMA3_8B = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}


class TestNormParamCount:
    def test_llama3_8b(self):
        assert norm_param_count(LLAMA3_8B) == (2 * 32 + 1) * 4096 == 266_240

    def test_qwen3_8b_per_head_qk_norm(self):
        cfg = dict(LLAMA3_8B, num_hidden_layers=36, head_dim=128, qk_norm="head")
        assert norm_param_count(cfg) == 36 * (2 * 4096 + 2 * 128) + 4096

    def test_olmo2_7b_full_qk_norm(self):
        cfg = {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "qk_norm": "full"}
        assert norm_param_count(cfg) == 528_384

    def test_gemma2_9b_four_norms_per_layer(self):
        cfg = {
            "hidden_size": 3584,
            "num_hidden_layers": 42,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
        }
        assert norm_param_count(dict(cfg, norms_per_layer=4)) == 605_696

    def test_qk_norm_with_gqa_and_explicit_head_dim(self):
        cfg = {
            "hidden_size": 48,
            "num_hidden_layers": 3,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "head_dim": 16,
        }
        assert norm_param_count({**cfg, "qk_norm": "full"}) == 3 * (2 * 48 + (6 + 2) * 16) + 48
        assert norm_param_count({**cfg, "qk_norm": "head", "norms_per_layer": 0}) == 3 * 2 * 16 + 48

    def test_gpt2_layernorm_with_bias(self):
        cfg = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "norm_bias": True}
        assert norm_param_count(cfg) == 38_400

    def test_matches_an_instantiated_stack(self):
        layers, d, heads, hd = 3, 24, 4, 6
        modules = []
        for _ in range(layers):
            modules += [RMSNorm(d), RMSNorm(d), RMSNorm(hd), RMSNorm(hd)]
        modules.append(RMSNorm(d))
        total = sum(p.numel() for m in modules for p in m.parameters())
        cfg = {"hidden_size": d, "num_hidden_layers": layers, "num_attention_heads": heads, "qk_norm": "head"}
        assert norm_param_count(cfg) == total

    def test_config_not_modified(self):
        cfg = dict(LLAMA3_8B)
        norm_param_count(cfg)
        assert cfg == LLAMA3_8B

    @pytest.mark.parametrize("change", [{"qk_norm": "both"}, {"hidden_size": 0}, {"num_hidden_layers": -1}])
    def test_errors(self, change):
        with pytest.raises(ValueError):
            norm_param_count(dict(LLAMA3_8B, **change))


class TestTraffic:
    def test_one_token_of_llama3_8b_in_bf16(self):
        assert norm_traffic_bytes(1, 4096, 2, fused=False) == 49_152
        assert norm_traffic_bytes(1, 4096, 2, fused=True) == 40_960

    def test_fusion_saves_one_fifth_of_the_token_traffic(self):
        unfused = norm_traffic_bytes(8192, 4096, 2, fused=False)
        fused = norm_traffic_bytes(8192, 4096, 2, fused=True)
        assert (unfused - fused) == 8192 * 4096 * 2
        assert fused / unfused == pytest.approx(0.8, rel=1e-4)

    @pytest.mark.parametrize("args", [(0, 4096, 2), (1, 0, 2), (1, 4096, 0)])
    def test_errors(self, args):
        with pytest.raises(ValueError):
            norm_traffic_bytes(*args, fused=True)


class TestModule:
    def test_module_calls_llama_or_gemma_norm(self):
        norm = RMSNorm(D, eps=1e-5)
        assert list(norm.state_dict()) == ["weight"] and torch.equal(norm.weight.detach(), torch.ones(D))
        x = activations(seed=29).float()
        assert torch.equal(norm(x), hf_llama_rmsnorm(x, norm.weight, 1e-5))
        gemma = RMSNorm(D, eps=1e-6, offset=True)
        assert torch.equal(gemma.weight.detach(), torch.zeros(D))
        x = activations(seed=16).float()
        assert torch.equal(gemma(x), gemma_rms_norm(x, gemma.weight.detach(), 1e-6))
