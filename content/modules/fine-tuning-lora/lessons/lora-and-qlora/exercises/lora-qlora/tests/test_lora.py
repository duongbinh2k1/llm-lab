import copy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from lora import (
    LoRALinear,
    MemoryReport,
    NF4Linear,
    adapter_state_dict,
    blockwise_dequantize,
    blockwise_quantize,
    dequantize_nf4,
    dynamic_codebook,
    inject_lora,
    load_adapter,
    memory_report,
    nf4_bytes,
    nf4_codebook,
    pack_nibbles,
    quantize_linears,
    quantize_nf4,
    unpack_nibbles,
)
from scipy.stats import norm
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

torch.set_num_threads(1)
# The table in bitsandbytes 0.51.0 (functional.get_4bit_type("nf4")), rounded to 6 decimals.
BNB_NF4 = [-1.0, -0.696193, -0.525073, -0.394917, -0.284441, -0.184773, -0.09105, 0.0]
BNB_NF4 += [0.07958, 0.16093, 0.246112, 0.337915, 0.44071, 0.562617, 0.722957, 1.0]


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def randn(*shape, seed=0, scale=1.0):
    return scale * torch.randn(shape, generator=gen(seed))


def linear(d_in=12, d_out=8, bias=False, seed=0, dtype=torch.float32):
    layer = nn.Linear(d_in, d_out, bias=bias)
    with torch.no_grad():
        layer.weight.copy_(randn(d_out, d_in, seed=seed, scale=0.1))
        if bias:
            layer.bias.copy_(randn(d_out, seed=seed + 100))
    return layer.to(dtype)


class Block(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.q_proj, self.v_proj = linear(8, 8, seed=seed), linear(8, 4, seed=seed + 1)
        self.o_proj, self.norm = linear(4, 8, seed=seed + 2), nn.LayerNorm(8)

    def forward(self, x):
        return x + self.o_proj(torch.tanh(self.q_proj(self.norm(x)))[..., :4] * self.v_proj(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 8)
        with torch.no_grad():
            self.embed.weight.copy_(randn(10, 8, seed=50))
        self.blocks = nn.ModuleList([Block(1), Block(11)])
        self.lm_head = linear(8, 10, seed=30)

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(x)


class ProductShapes(TorchDispatchMode):
    """Shapes of the results of every matrix product."""

    def __init__(self):
        super().__init__()
        self.seen = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket.__name__ in {"mm", "matmul", "bmm", "addmm", "linear", "einsum"}:
            self.seen.add(tuple(out.shape))
        return out


IDS = torch.arange(10).view(2, 5)


def trained(layer, seed=9):
    """Give the adapter a non-zero B, as after some training."""
    with torch.no_grad():
        layer.lora_B.copy_(randn(*layer.lora_B.shape, seed=seed, scale=0.1))
    return layer


# ---------------------------------------------------------------- one LoRA layer
def test_a_fresh_adapter_changes_nothing():
    base = linear(bias=True)
    x = randn(3, 5, 12, seed=1)
    expected = base(x).detach()
    layer = LoRALinear(base, 4, 8.0, gen())
    assert torch.equal(layer(x), expected)
    assert layer.lora_A.shape == (4, 12) and layer.lora_B.shape == (8, 4)
    assert not layer.lora_B.any() and layer.lora_A.any()


def test_init_of_a_is_one_uniform_draw_scaled_by_the_fan_in():
    layer = LoRALinear(linear(), 4, 8.0, gen(7))
    expected = (2 * torch.rand((4, 12), generator=gen(7)) - 1) / math.sqrt(12)
    assert torch.allclose(layer.lora_A, expected, atol=1e-7)


def test_only_the_adapter_is_trainable():
    layer = LoRALinear(linear(bias=True), 2, 2.0)
    assert {n for n, p in layer.named_parameters() if p.requires_grad} == {"lora_A", "lora_B"}


def test_forward_adds_the_scaled_low_rank_update():
    base = linear(bias=True)
    layer = trained(LoRALinear(base, 4, 8.0, gen()))
    x = randn(6, 12, seed=2)
    full = base.weight + 8.0 / 4 * layer.lora_B @ layer.lora_A
    assert torch.allclose(layer(x), F.linear(x, full, base.bias), atol=1e-5)
    assert torch.allclose(layer.delta_weight(), full - base.weight, atol=1e-6)
    assert not layer.delta_weight().requires_grad


def test_scaling_is_alpha_over_r_or_over_its_square_root():
    assert LoRALinear(linear(), 4, 6.0).scaling == pytest.approx(1.5)
    assert LoRALinear(linear(), 4, 6.0, use_rslora=True).scaling == pytest.approx(3.0)


def test_at_the_first_step_only_b_has_a_gradient():
    layer = LoRALinear(linear(), 4, 8.0, gen())
    x, g = randn(6, 12, seed=2), randn(6, 8, seed=3)
    (layer(x) * g).sum().backward()
    assert layer.base.weight.grad is None
    assert not layer.lora_A.grad.any()
    # dL/dB = scaling * G A^T, where G = g^T x is the gradient full fine-tuning would give W
    assert torch.allclose(layer.lora_B.grad, 2.0 * (g.T @ x) @ layer.lora_A.T, atol=1e-5)


def test_after_b_moves_a_gets_a_gradient():
    layer = trained(LoRALinear(linear(), 4, 8.0, gen()))
    x, g = randn(6, 12, seed=2), randn(6, 8, seed=3)
    (layer(x) * g).sum().backward()
    assert torch.allclose(layer.lora_A.grad, 2.0 * layer.lora_B.T @ (g.T @ x), atol=1e-5)


def test_the_adapter_stays_float32_over_a_bf16_base():
    layer = trained(LoRALinear(linear(dtype=torch.bfloat16), 2, 2.0, gen()))
    out = layer(randn(3, 12).to(torch.bfloat16))
    assert out.dtype == torch.bfloat16
    assert layer.lora_A.dtype == layer.lora_B.dtype == layer.delta_weight().dtype == torch.float32


def test_lora_errors():
    for rank, alpha in ((0, 1.0), (9, 1.0), (2, 0.0)):
        with pytest.raises(ValueError):
            LoRALinear(linear(), rank, alpha)


def test_forward_never_builds_the_full_update():
    layer = trained(LoRALinear(linear(12, 8), 3, 3.0, gen()))
    with torch.no_grad(), ProductShapes() as delta:
        layer.delta_weight()
    with torch.no_grad(), ProductShapes() as forward:
        layer(randn(5, 12))
    assert (8, 12) in delta.seen or (12, 8) in delta.seen  # the recorder works
    assert forward.seen and not forward.seen & {(8, 12), (12, 8)}


def test_the_adapter_computes_in_float32_over_a_bf16_base():
    base = nn.Linear(256, 64, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        base.weight.zero_()
    layer = trained(LoRALinear(base, 8, 8.0, gen()))
    x = randn(32, 256, seed=2).to(torch.bfloat16)
    exact = x.double() @ layer.lora_A.double().T @ layer.lora_B.double().T
    error = (layer(x).double() - exact).norm() / exact.norm()
    assert error < 0.0025  # one rounding to BF16; an adapter run in BF16 rounds A, B and both products


# ---------------------------------------------------------------- merge and unmerge
def test_merge_keeps_the_function_and_unmerge_undoes_it():
    layer = trained(LoRALinear(linear(bias=True), 4, 8.0, gen()))
    x = randn(6, 12, seed=2)
    before, weight = layer(x).detach(), layer.base.weight.clone()
    layer.merge()
    assert layer.merged and torch.allclose(layer.base(x), before, atol=1e-5)
    assert torch.allclose(layer(x), before, atol=1e-5)
    layer.unmerge()
    assert not layer.merged and torch.allclose(layer.base.weight, weight, atol=1e-6)
    assert torch.allclose(layer(x), before, atol=1e-5)


def test_merge_state_errors():
    layer = LoRALinear(linear(), 2, 2.0)
    with pytest.raises(RuntimeError):
        layer.unmerge()
    layer.merge()
    with pytest.raises(RuntimeError):
        layer.merge()


def test_merge_into_bf16_rounds_the_exact_sum_once():
    layer = trained(LoRALinear(linear(64, 32, dtype=torch.bfloat16), 4, 0.5, gen()))
    exact = layer.base.weight.float() + layer.delta_weight()
    original = layer.base.weight.clone()
    layer.merge()
    assert layer.base.weight.dtype == torch.bfloat16
    assert torch.equal(layer.base.weight, exact.to(torch.bfloat16))
    layer.unmerge()
    assert not torch.equal(layer.base.weight, original)


def test_a_small_update_vanishes_when_merged_into_bf16():
    base = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        base.weight.fill_(1.0)
    layer = LoRALinear(base, 1, 1.0, gen())
    with torch.no_grad():
        layer.lora_A.fill_(1.0)
        layer.lora_B.fill_(0.003)  # below half the BF16 spacing just above 1, 2**-8
    assert (layer.delta_weight() > 0.002).all()
    layer.merge()
    assert (base.weight == 1.0).all()


# ---------------------------------------------------------------- injection and adapter files
def test_inject_wraps_the_targets_and_freezes_the_rest():
    model = Net()
    names = inject_lora(model, ["q_proj", "v_proj"], 2, 4.0, seed=0)
    assert names == ["blocks.0.q_proj", "blocks.0.v_proj", "blocks.1.q_proj", "blocks.1.v_proj"]
    assert all(isinstance(model.get_submodule(n), LoRALinear) for n in names)
    assert isinstance(model.blocks[0].o_proj, nn.Linear) and isinstance(model.lm_head, nn.Linear)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {f"{n}.{part}" for n in names for part in ("lora_A", "lora_B")}


def test_inject_matches_the_whole_last_component():
    model = Net()
    model.v_proj_extra = linear(8, 8)
    model.q_proj = nn.Sequential(linear(8, 8))
    assert inject_lora(model, ["q_proj", "v_proj"], 2, 4.0, seed=0) == [
        f"blocks.{i}.{n}" for i in (0, 1) for n in ("q_proj", "v_proj")
    ]


def test_inject_keeps_the_logits_and_draws_a_from_one_generator():
    model = Net()
    expected = model(IDS).detach()
    names = inject_lora(model, {"v_proj", "o_proj"}, 2, 4.0, seed=3)
    assert torch.allclose(model(IDS), expected, atol=1e-6)
    g = gen(3)
    for name in names:
        layer = model.get_submodule(name)
        draw = (2 * torch.rand((2, layer.base.in_features), generator=g) - 1) / math.sqrt(layer.base.in_features)
        assert torch.allclose(layer.lora_A, draw, atol=1e-7)


def test_inject_errors_leave_the_model_unchanged():
    model = Net()
    for targets, rank in ((["q_proj", "query"], 2), ([], 2), (["norm"], 2), (["q_proj", "v_proj"], 5)):
        with pytest.raises(ValueError):
            inject_lora(model, targets, rank, 1.0, seed=0)
        assert all(p.requires_grad for p in model.parameters())
        assert not any(isinstance(m, LoRALinear) for m in model.modules())
    inject_lora(model, ["q_proj"], 2, 1.0, seed=0)
    with pytest.raises(ValueError):
        inject_lora(model, ["v_proj"], 2, 1.0, seed=0)


def test_inject_passes_alpha_and_rslora_to_every_layer():
    for use_rslora, expected in ((False, 1.5), (True, 3.0)):
        model = Net()
        names = inject_lora(model, ["q_proj", "v_proj"], 4, 6.0, seed=0, use_rslora=use_rslora)
        for name in names:
            layer = trained(model.get_submodule(name))
            assert torch.allclose(layer.delta_weight(), expected * layer.lora_B @ layer.lora_A, atol=1e-6)


def test_inject_rejects_a_bad_rank_or_alpha_before_freezing():
    model = Net()
    for rank, alpha in ((0, 1.0), (2, 0.0), (2, -1.0)):
        with pytest.raises(ValueError):
            inject_lora(model, ["q_proj"], rank, alpha, seed=0)
        assert all(p.requires_grad for p in model.parameters())
        assert not any(isinstance(m, LoRALinear) for m in model.modules())


def test_adapter_file_holds_only_the_adapter_and_moves_to_another_copy():
    model, other = Net(), Net()
    names = inject_lora(model, ["q_proj", "o_proj"], 2, 4.0, seed=0)
    for name in names:
        trained(model.get_submodule(name))
    state = adapter_state_dict(model)
    assert set(state) == {f"{n}.{part}" for n in names for part in ("lora_A", "lora_B")}
    assert sum(t.numel() for t in state.values()) == 2 * (2 * (8 + 8) + 2 * (4 + 8))
    inject_lora(other, ["q_proj", "o_proj"], 2, 4.0, seed=99)
    load_adapter(other, state)
    assert torch.allclose(other(IDS), model(IDS), atol=1e-6)
    with torch.no_grad():
        model.blocks[0].q_proj.lora_B.zero_()
    assert state["blocks.0.q_proj.lora_B"].any()


def test_load_adapter_errors():
    model = Net()
    inject_lora(model, ["q_proj"], 2, 4.0, seed=0)
    state = adapter_state_dict(model)
    before = copy.deepcopy(state)
    missing = {k: v for k, v in state.items() if k != "blocks.1.q_proj.lora_B"}
    wrong_rank = {**{k: v + 1 for k, v in state.items()}, "blocks.1.q_proj.lora_A": torch.zeros(3, 8)}
    for bad in (missing, {**state, "x.lora_A": torch.zeros(1)}, wrong_rank):
        with pytest.raises(ValueError):
            load_adapter(model, bad)
    assert all(torch.equal(v, before[k]) for k, v in adapter_state_dict(model).items())
    model.blocks[0].q_proj.merge()
    with pytest.raises(RuntimeError):
        load_adapter(model, state)


def test_loading_copies_the_adapter_and_checks_every_layer_for_a_merge():
    model = Net()
    inject_lora(model, ["q_proj"], 2, 4.0, seed=0)
    state = adapter_state_dict(model)
    load_adapter(model, state)
    with torch.no_grad():
        model.blocks[0].q_proj.lora_B.add_(1.0)
    assert not state["blocks.0.q_proj.lora_B"].any()
    model.blocks[1].q_proj.merge()
    with pytest.raises(RuntimeError):
        load_adapter(model, state)


# ---------------------------------------------------------------- the NF4 codebook
def test_nf4_codebook_matches_the_bitsandbytes_table():
    code = nf4_codebook()
    assert code.dtype == torch.float32 and code.shape == (16,)
    assert code.tolist() == pytest.approx(BNB_NF4, abs=1e-5)


def test_nf4_codebook_matches_scipy_quantiles():
    positive = norm.ppf(np.linspace(0.9677083, 0.5, 9)[:-1])
    negative = -norm.ppf(np.linspace(0.9677083, 0.5, 8)[:-1])
    expected = np.sort(np.concatenate([negative, [0.0], positive])) / positive.max()
    assert np.allclose(nf4_codebook().numpy(), expected, atol=1e-6)


# ---------------------------------------------------------------- blocks and packing
def test_blockwise_quantize_matches_a_loop_over_values():
    x = randn(150, seed=4)
    code = nf4_codebook()
    codes, absmax = blockwise_quantize(x, code, 64)
    assert codes.dtype == torch.uint8 and codes.shape == (150,) and absmax.shape == (3,)
    for i, value in enumerate(x.tolist()):
        block = x[i // 64 * 64 : (i // 64 + 1) * 64]
        scale = block.abs().max().item()
        assert absmax[i // 64].item() == pytest.approx(scale)
        distances = (code - value / scale).abs()
        assert distances[int(codes[i])] <= distances.min() + 1e-6


def test_halfway_values_go_to_the_lower_level():
    codes, _ = blockwise_quantize(
        torch.tensor([1.0, 0.25, -0.25, 0.75, 0.26]), torch.tensor([-1, -0.5, 0, 0.5, 1.0]), 8
    )
    assert codes.tolist() == [4, 2, 1, 3, 3]


def test_the_largest_value_of_each_block_is_exact():
    x = randn(4, 64, seed=5)
    codes, absmax = blockwise_quantize(x, nf4_codebook(), 64)
    back = blockwise_dequantize(codes, absmax, nf4_codebook(), 64).view(4, 64)
    rows = torch.arange(4)
    peak = x.abs().argmax(dim=1)
    assert torch.allclose(back[rows, peak], x[rows, peak], atol=1e-6)


def test_an_outlier_only_damages_its_own_block():
    x = randn(2, 64, seed=6, scale=0.01)
    clean = dequantize_nf4(quantize_nf4(x, double_quant=False))
    x[0, 0] = 5.0
    dirty = dequantize_nf4(quantize_nf4(x, double_quant=False))
    assert torch.equal(clean[1], dirty[1])
    assert not dirty[0, 1:].any()


def test_a_zero_block_stays_zero():
    x = torch.cat([torch.zeros(64), randn(64)])
    codes, absmax = blockwise_quantize(x, nf4_codebook(), 64)
    assert absmax[0] == 0 and not blockwise_dequantize(codes, absmax, nf4_codebook(), 64)[:64].any()


def test_a_zero_block_gets_the_code_of_zero():
    x = torch.cat([torch.zeros(64), randn(192)])
    codes, _ = blockwise_quantize(x, nf4_codebook(), 64)
    assert (codes[:64] == 7).all()
    assert not dequantize_nf4(quantize_nf4(x))[:64].any()


def test_blockwise_quantize_errors():
    for x, block in ((torch.ones(4), 0), (torch.empty(0), 4), (torch.tensor([1.0, float("nan")]), 4)):
        with pytest.raises(ValueError):
            blockwise_quantize(x, nf4_codebook(), block)


def test_infinite_values_are_rejected():
    for bad in (float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            blockwise_quantize(torch.tensor([1.0, bad]), nf4_codebook(), 4)


def test_nibbles_pack_high_half_first():
    codes = torch.tensor([1, 2, 15, 0, 7], dtype=torch.uint8)
    packed = pack_nibbles(codes)
    assert packed.dtype == torch.uint8 and packed.tolist() == [0x12, 0xF0, 0x70]
    assert unpack_nibbles(packed, 5).tolist() == codes.tolist()


def test_nibble_errors():
    for bad in (torch.tensor([16], dtype=torch.uint8), torch.tensor([1]), torch.zeros(2, 2, dtype=torch.uint8)):
        with pytest.raises(ValueError):
            pack_nibbles(bad)
    for n in (4, 7):
        with pytest.raises(ValueError):
            unpack_nibbles(torch.zeros(3, dtype=torch.uint8), n)


# ---------------------------------------------------------------- a weight in NF4
def test_quantize_nf4_without_double_quantization():
    w = randn(30, 20, seed=1, scale=0.02)
    keep = w.clone()
    q = quantize_nf4(w, double_quant=False)
    codes, scales = blockwise_quantize(w, nf4_codebook(), 64)
    assert torch.equal(q.packed, pack_nibbles(codes)) and torch.equal(q.scales, scales)
    assert q.scale_codes is None and q.scale_absmax is None and q.scale_mean is None
    expected = blockwise_dequantize(codes, scales, nf4_codebook(), 64).view(30, 20)
    assert torch.allclose(dequantize_nf4(q), expected, atol=1e-7)
    assert torch.equal(w, keep)


def test_double_quantization_stores_centred_fp8_scales():
    w = randn(200, 100, seed=1, scale=0.02)
    single, double = quantize_nf4(w, False), quantize_nf4(w)
    assert torch.equal(single.packed, double.packed) and double.scales is None
    mean = single.scales.mean()
    codes, absmax = blockwise_quantize(single.scales - mean, dynamic_codebook(), 256)
    assert double.scale_codes.dtype == torch.uint8 and double.scale_codes.shape == codes.shape
    assert double.scale_mean.item() == pytest.approx(mean.item(), rel=1e-5)
    # the mean may differ in its last bit, so compare the centred scales, not the codes
    assert torch.allclose(double.scale_absmax, absmax, rtol=1e-4)
    scales = blockwise_dequantize(codes, absmax, dynamic_codebook(), 256) + mean
    stored = blockwise_dequantize(double.scale_codes, double.scale_absmax, dynamic_codebook(), 256) + double.scale_mean
    assert torch.allclose(stored, scales, rtol=1e-5)
    assert torch.allclose(scales, single.scales, rtol=0.02)
    expected = dequantize_nf4(single) * (scales / single.scales).repeat_interleave(64)[:20000].view(200, 100)
    assert torch.allclose(dequantize_nf4(double), expected, atol=1e-6)


def test_nf4_bytes_count_every_tensor():
    w = randn(256, 512)  # 131072 weights, 2048 blocks, 8 blocks of scales
    assert nf4_bytes(quantize_nf4(w, False)) == 65536 + 4 * 2048
    assert nf4_bytes(quantize_nf4(w)) == 65536 + 2048 + 4 * 8 + 4
    assert nf4_bytes(quantize_nf4(randn(3, 43))) == 65 + 3 + 4 + 4


def test_relative_error_on_normal_weights():
    w = randn(256, 256, scale=0.02)
    error = ((dequantize_nf4(quantize_nf4(w)) - w).norm() / w.norm()).item()
    uniform, scale = torch.linspace(-1, 1, 15), w.view(-1, 64).abs().amax(1, keepdim=True)
    codes, _ = blockwise_quantize(w, uniform, 64)
    int4 = ((uniform[codes.long()].view(-1, 64) * scale).view(256, 256) - w).norm() / w.norm()
    assert 0.07 < error < 0.11 and error < int4


def test_the_dtype_of_the_weight_comes_back():
    w = randn(16, 16).to(torch.bfloat16)
    assert dequantize_nf4(quantize_nf4(w)).dtype == torch.bfloat16


# ---------------------------------------------------------------- QLoRA
def test_nf4_linear_has_no_parameters_and_passes_gradients_to_its_input():
    source = linear(bias=True)
    layer = NF4Linear(source)
    assert list(layer.parameters()) == []
    x = randn(5, 12).requires_grad_()
    out = layer(x)
    weight = dequantize_nf4(quantize_nf4(source.weight))
    assert torch.allclose(out, F.linear(x, weight, source.bias), atol=1e-6)
    g = randn(5, 8, seed=3)
    (out * g).sum().backward()
    assert torch.allclose(x.grad, g @ weight, atol=1e-5)


def test_nf4_linear_runs_in_the_dtype_of_its_input():
    source = linear(bias=True)
    layer = NF4Linear(source)
    x = randn(5, 12).to(torch.bfloat16)
    out = layer(x)
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), F.linear(x.float(), layer.weight, source.bias), atol=0.05)


def test_quantize_linears_skips_the_head():
    model = Net()
    names = quantize_linears(model)
    assert names == [f"blocks.{i}.{n}" for i in (0, 1) for n in ("q_proj", "v_proj", "o_proj")]
    assert isinstance(model.lm_head, nn.Linear) and isinstance(model.blocks[1].o_proj, NF4Linear)
    assert "lm_head" in quantize_linears(Net(), skip=())


def test_quantize_linears_passes_double_quant_and_skips_whole_names():
    model = Net()
    names = quantize_linears(model, skip=("proj", "v_proj"), double_quant=False)
    assert names == ["blocks.0.q_proj", "blocks.0.o_proj", "blocks.1.q_proj", "blocks.1.o_proj", "lm_head"]
    assert all(model.get_submodule(n).quantized.scales is not None for n in names)


def test_qlora_gradients_are_those_of_lora_over_the_dequantized_weight():
    quant, plain = Net(), Net()
    names = quantize_linears(quant)
    with torch.no_grad():
        for n in names:
            plain.get_submodule(n).weight.copy_(quant.get_submodule(n).weight)
    grads = []
    for model in (quant, plain):
        for n in inject_lora(model, ["q_proj", "v_proj", "o_proj"], 2, 4.0, seed=0):
            trained(model.get_submodule(n))
        F.cross_entropy(model(IDS).flatten(0, 1), IDS.flatten()).backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.requires_grad})
    assert len(grads[0]) == 12 and grads[0].keys() == grads[1].keys()
    assert all(torch.allclose(grads[0][k], grads[1][k], atol=1e-6) for k in grads[0])


def test_merging_into_nf4_requantizes_and_is_lossy():
    layer = trained(LoRALinear(NF4Linear(linear(64, 32)), 4, 1.0, gen()))
    target = layer.base.weight + layer.delta_weight()
    stored = copy.deepcopy(layer.base.quantized)
    layer.merge()
    assert torch.equal(layer.base.quantized.packed, quantize_nf4(target).packed)
    assert not torch.allclose(layer.base.weight, target, atol=1e-4)
    layer.unmerge()
    assert not torch.equal(layer.base.quantized.packed, stored.packed)


def test_memory_report_counts_base_and_training_bytes():
    model = Net()
    linear_values = 2 * (64 + 32 + 32)
    everything = sum(p.numel() for p in model.parameters())
    assert memory_report(model) == MemoryReport(0, everything, 16 * everything)
    quantize_linears(model)
    inject_lora(model, ["q_proj"], 2, 4.0, seed=0)
    nf4 = 2 * ((32 + 1 + 4 + 4) + 2 * (16 + 1 + 4 + 4))
    base = 4 * (everything - linear_values) + nf4
    adapter = 2 * 2 * (8 + 8)
    assert memory_report(model) == MemoryReport(base, adapter, base + 16 * adapter)


def test_memory_report_counts_buffers_and_the_width_of_each_dtype():
    model = nn.Sequential(linear(8, 4, bias=True), nn.BatchNorm1d(4)).to(torch.bfloat16)
    model.requires_grad_(False)
    # weight 32, bias 4, BatchNorm weight and bias 8, running mean and variance 8 in BF16; one int64 counter
    assert memory_report(model) == MemoryReport(2 * 52 + 8, 0, 2 * 52 + 8)
    quantize_linears(model, skip=())
    assert memory_report(model).base_bytes == 2 * 20 + 8 + (16 + 1 + 4 + 4)


def test_memory_report_counts_a_tied_matrix_once():
    model = nn.ModuleDict({"embed": nn.Embedding(10, 8), "lm_head": nn.Linear(8, 10, bias=False)})
    model["lm_head"].weight = model["embed"].weight
    model.requires_grad_(False)
    assert memory_report(model) == MemoryReport(320, 0, 320)


@pytest.mark.parametrize("quantized", [False, True])
def test_training_the_adapter_lowers_the_loss_and_leaves_the_base(quantized):
    model = Net()
    if quantized:
        quantize_linears(model)
    inject_lora(model, ["q_proj", "v_proj", "o_proj"], 4, 8.0, seed=0)
    base = [m.base.weight.clone() for m in model.modules() if isinstance(m, LoRALinear)]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    losses = []
    for _ in range(150):
        loss = F.cross_entropy(model(IDS).flatten(0, 1), (IDS.flatten() * 3 + 1) % 10)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
    after = [m.base.weight for m in model.modules() if isinstance(m, LoRALinear)]
    assert all(torch.equal(a, b) for a, b in zip(base, after, strict=True))
