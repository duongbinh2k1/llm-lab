import math

import pytest
import torch
from decoder import (
    Attention,
    DecoderBlock,
    DecoderConfig,
    DecoderLM,
    causal_mask,
    count_parameters,
    forward_flops_per_token,
    init_weights,
)
from torch.utils.flop_counter import FlopCounterMode

CFG = DecoderConfig(vocab_size=61, d_model=32, n_layers=3, n_heads=4, n_kv_heads=2, d_ff=80)
TIED = DecoderConfig(vocab_size=61, d_model=32, n_layers=2, n_heads=4, n_kv_heads=1, d_ff=64, tie_embeddings=True)
LLAMA3_8B = DecoderConfig(vocab_size=128256, d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8, d_ff=14336)


def make_model(cfg=CFG, seed=0, std=0.2):
    torch.manual_seed(seed)
    model = DecoderLM(cfg).double()
    init_weights(model, std=std)
    with torch.no_grad():  # non-trivial norm gains so that a skipped norm is visible
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.add_(0.3 * torch.randn(p.shape, dtype=p.dtype))
    return model


def token_ids(cfg=CFG, batch=2, n=12, seed=1):
    return torch.randint(0, cfg.vocab_size, (batch, n), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- independent reference, from the state_dict only
def ref_rms(x, w, eps):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * w


def ref_rope(x, positions, base):
    """x (batch, heads, n, hd); pairs (i, i + hd/2) rotated by positions * base**(-2i/hd)."""
    hd = x.shape[-1]
    half = hd // 2
    freqs = torch.tensor([base ** (-2.0 * i / hd) for i in range(half)], dtype=torch.float64)
    ang = positions.double()[:, None] * freqs[None, :]
    c, s = torch.cos(ang), torch.sin(ang)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1)


def ref_attention(h, sd, p, cfg, positions):
    batch, n, _ = h.shape
    hd = cfg.d_model // cfg.n_heads if cfg.head_dim is None else cfg.head_dim
    q = (h @ sd[p + "attn.q_proj.weight"].T).view(batch, n, cfg.n_heads, hd).transpose(1, 2)
    k = (h @ sd[p + "attn.k_proj.weight"].T).view(batch, n, cfg.n_kv_heads, hd).transpose(1, 2)
    v = (h @ sd[p + "attn.v_proj.weight"].T).view(batch, n, cfg.n_kv_heads, hd).transpose(1, 2)
    q, k = ref_rope(q, positions, cfg.rope_base), ref_rope(k, positions, cfg.rope_base)
    group = cfg.n_heads // cfg.n_kv_heads
    out = torch.empty_like(q)
    for head in range(cfg.n_heads):
        scores = q[:, head] @ k[:, head // group].transpose(-1, -2) / math.sqrt(hd)
        allowed = torch.arange(n)[None, :] <= torch.arange(n)[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        out[:, head] = torch.softmax(scores, dim=-1) @ v[:, head // group]
    out = out.transpose(1, 2).reshape(batch, n, cfg.n_heads * hd)
    return out @ sd[p + "attn.o_proj.weight"].T


def ref_block(x, sd, p, cfg, positions):
    h = ref_rms(x, sd[p + "attn_norm.weight"], cfg.rms_eps)
    x = x + ref_attention(h, sd, p, cfg, positions)
    h = ref_rms(x, sd[p + "mlp_norm.weight"], cfg.rms_eps)
    gate, up = h @ sd[p + "mlp.gate_proj.weight"].T, h @ sd[p + "mlp.up_proj.weight"].T
    return x + (gate * torch.sigmoid(gate) * up) @ sd[p + "mlp.down_proj.weight"].T


def ref_logits(model, ids):
    cfg, sd = model.config, model.state_dict()
    positions = torch.arange(ids.shape[1])
    x = sd["embed.weight"][ids]
    for i in range(cfg.n_layers):
        x = ref_block(x, sd, f"blocks.{i}.", cfg, positions)
    return ref_rms(x, sd["norm.weight"], cfg.rms_eps) @ sd["lm_head.weight"].T


def close(a, b, tol=1e-10):
    return torch.allclose(a, b, rtol=tol, atol=tol)


class TestConfig:
    def test_head_dim_default_and_override(self):
        assert CFG.hd == 8
        assert DecoderConfig(10, 32, 1, 4, 4, 8, head_dim=16).hd == 16

    @pytest.mark.parametrize("kwargs", [{"n_kv_heads": 3}, {"d_model": 0}, {"head_dim": 7}, {"vocab_size": 0}])
    def test_invalid(self, kwargs):
        base = {"vocab_size": 10, "d_model": 32, "n_layers": 1, "n_heads": 4, "n_kv_heads": 2, "d_ff": 8}
        with pytest.raises(ValueError):
            DecoderConfig(**{**base, **kwargs})


class TestCausalMask:
    def test_square_is_lower_triangular(self):
        assert torch.equal(causal_mask(3, 3), torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool))

    def test_queries_are_the_last_positions(self):
        expected = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        assert torch.equal(causal_mask(2, 5), expected)

    def test_single_decode_query_sees_everything(self):
        assert causal_mask(1, 7).all()


class TestAttention:
    def test_query_head_uses_kv_head_h_over_group(self):
        # only kv head 1 has a non-zero value projection; with o_proj = identity the output of query head h is
        # non-zero iff h // (n_heads // n_kv_heads) == 1, i.e. heads 2 and 3 of CFG (4 heads, 2 kv heads)
        torch.manual_seed(4)
        attn = Attention(CFG).double()
        hd = CFG.hd
        with torch.no_grad():
            attn.v_proj.weight[:hd].zero_()
            attn.o_proj.weight.copy_(torch.eye(CFG.d_model, dtype=torch.float64))
        x = torch.randn(1, 5, CFG.d_model, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        out, _ = attn(x, torch.arange(5))
        per_head = out.view(1, 5, CFG.n_heads, hd).abs().amax(dim=(0, 1, 3))
        assert per_head[0] == 0 and per_head[1] == 0
        assert per_head[2] > 0 and per_head[3] > 0


class TestBlock:
    def test_submodule_names(self):
        names = [n for n, _ in DecoderBlock(CFG).named_parameters()]
        assert names == [
            "attn_norm.weight",
            "attn.q_proj.weight",
            "attn.k_proj.weight",
            "attn.v_proj.weight",
            "attn.o_proj.weight",
            "mlp_norm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]

    def test_zero_output_projections_make_the_block_the_identity(self):
        block = make_model().blocks[0]
        with torch.no_grad():
            block.attn.o_proj.weight.zero_()
            block.mlp.down_proj.weight.zero_()
        x = torch.randn(2, 5, CFG.d_model, dtype=torch.float64)
        out, _ = block(x, torch.arange(5))
        assert torch.equal(out, x)

    def test_block_matches_the_reference(self):
        model = make_model()
        x = torch.randn(2, 6, CFG.d_model, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        out, _ = model.blocks[1](x, torch.arange(6))
        assert close(out, ref_block(x, model.state_dict(), "blocks.1.", CFG, torch.arange(6)))

    def test_attention_update_is_added_to_the_unnormalised_input(self):
        # with the MLP silenced, a pre-norm block adds attn(norm(x)), which does not change when x is scaled
        block = make_model().blocks[0]
        with torch.no_grad():
            block.mlp.down_proj.weight.zero_()
        x = torch.randn(1, 4, CFG.d_model, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
        out1, _ = block(x, torch.arange(4))
        out2, _ = block(10 * x, torch.arange(4))
        assert close(out2 - 10 * x, out1 - x, tol=1e-4)

    def test_returns_the_cache_of_this_call(self):
        block = make_model().blocks[0]
        _, (k, v) = block(torch.randn(3, 5, CFG.d_model, dtype=torch.float64), torch.arange(5))
        assert k.shape == v.shape == (3, CFG.n_kv_heads, 5, CFG.hd)


class TestModel:
    def test_logits_match_the_reference(self):
        model, ids = make_model(), token_ids()
        logits, _ = model(ids)
        assert logits.shape == (2, 12, CFG.vocab_size)
        assert close(logits, ref_logits(model, ids))

    def test_tied_model_matches_the_reference(self):
        model, ids = make_model(TIED), token_ids(TIED)
        assert model.lm_head.weight is model.embed.weight
        assert close(model(ids)[0], ref_logits(model, ids))

    def test_final_norm_is_applied_once_before_the_head(self):
        model, ids = make_model(), token_ids()
        calls = []
        handle = model.norm.register_forward_hook(lambda m, a, out: calls.append(out))
        try:
            logits, _ = model(ids)
        finally:
            handle.remove()
        assert len(calls) == 1
        assert close(logits, model.lm_head(calls[0]))

    def test_logits_stay_bounded_when_the_residual_stream_blows_up(self):
        model, ids = make_model(), token_ids()
        with torch.no_grad():
            model.blocks[-1].mlp.down_proj.weight.mul_(1000.0)
            logits, _ = model(ids)
        # |logit| <= ||norm(h)|| * ||row of lm_head||, and ||norm(h)|| <= sqrt(d) * max |gain|
        bound = math.sqrt(CFG.d_model) * model.norm.weight.abs().max() * model.lm_head.weight.norm(dim=1).max()
        assert logits.abs().max() <= bound * (1 + 1e-9)

    def test_causality_by_perturbation(self):
        model, ids = make_model(), token_ids()
        changed = ids.clone()
        changed[:, 7] = (changed[:, 7] + 1) % CFG.vocab_size
        a, _ = model(ids)
        b, _ = model(changed)
        assert torch.equal(a[:, :7], b[:, :7])
        assert not torch.equal(a[:, 7:], b[:, 7:])

    def test_decode_with_cache_matches_full_forward(self):
        model, ids = make_model(), token_ids()
        full, _ = model(ids)
        logits, past = model(ids[:, :5])
        steps = [logits]
        for t in range(5, ids.shape[1]):
            step, past = model(ids[:, t : t + 1], past)
            steps.append(step)
        assert close(torch.cat(steps, dim=1), full)
        assert past[0][0].shape == (2, CFG.n_kv_heads, 12, CFG.hd)

    def test_chunked_prefill_matches_full_forward(self):
        model, ids = make_model(), token_ids()
        full, _ = model(ids)
        first, past = model(ids[:, :4])
        second, past = model(ids[:, 4:9], past)
        third, _ = model(ids[:, 9:], past)
        assert close(torch.cat([first, second, third], dim=1), full)

    def test_forward_does_not_modify_the_cache(self):
        model, ids = make_model(), token_ids()
        _, past = model(ids[:, :6])
        saved = [(k.clone(), v.clone()) for k, v in past]
        model(ids[:, 6:8], past)
        assert all(torch.equal(k, k0) and torch.equal(v, v0) for (k, v), (k0, v0) in zip(past, saved, strict=True))


class TestInit:
    BIG = DecoderConfig(vocab_size=300, d_model=128, n_layers=8, n_heads=4, n_kv_heads=2, d_ff=344)

    def stds(self, std=0.02):
        torch.manual_seed(0)
        model = DecoderLM(self.BIG)
        init_weights(model, std=std)
        return model, {n: p.detach().std().item() for n, p in model.named_parameters()}

    def test_residual_projections_use_std_over_sqrt_2l(self):
        _, stds = self.stds()
        target = 0.02 / math.sqrt(2 * self.BIG.n_layers)
        for name in ("blocks.3.attn.o_proj.weight", "blocks.5.mlp.down_proj.weight"):
            assert stds[name] == pytest.approx(target, rel=0.05)

    def test_other_matrices_use_std(self):
        _, stds = self.stds()
        for name in ("embed.weight", "lm_head.weight", "blocks.0.attn.q_proj.weight", "blocks.7.mlp.up_proj.weight"):
            assert stds[name] == pytest.approx(0.02, rel=0.05)

    def test_norms_are_reset_to_one(self):
        model, _ = self.stds()
        with torch.no_grad():
            model.norm.weight.mul_(3.0)
        init_weights(model)
        assert all(torch.equal(p, torch.ones_like(p)) for n, p in model.named_parameters() if "norm" in n)

    def test_residual_stream_stays_bounded_with_depth(self):
        cfg = DecoderConfig(vocab_size=300, d_model=128, n_layers=24, n_heads=4, n_kv_heads=2, d_ff=344)
        torch.manual_seed(0)
        model = DecoderLM(cfg)
        init_weights(model)
        ids = token_ids(cfg, batch=2, n=32)
        with torch.no_grad():
            x = model.embed(ids)
            start = x.pow(2).mean().sqrt()
            for block in model.blocks:
                x, _ = block(x, torch.arange(32))
        assert x.pow(2).mean().sqrt() / start < 4.0


class TestCounts:
    @pytest.mark.parametrize("cfg", [CFG, TIED, DecoderConfig(50, 48, 2, 6, 3, 100, head_dim=4)])
    def test_matches_the_instantiated_model(self, cfg):
        assert count_parameters(cfg) == sum(p.numel() for p in DecoderLM(cfg).parameters())

    def test_llama3_8b(self):
        assert count_parameters(LLAMA3_8B) == 8_030_261_248

    def test_llama3_8b_if_it_were_tied(self):
        tied = DecoderConfig(128256, 4096, 32, 32, 8, 14336, tie_embeddings=True)
        assert count_parameters(tied) == 8_030_261_248 - 128256 * 4096

    def test_llama32_1b_tied(self):
        cfg = DecoderConfig(128256, 2048, 16, 32, 8, 8192, head_dim=64, tie_embeddings=True)
        assert count_parameters(cfg) == 1_235_814_400

    def test_llama2_7b_and_mistral_7b(self):
        assert count_parameters(DecoderConfig(32000, 4096, 32, 32, 32, 11008)) == 6_738_415_616
        assert count_parameters(DecoderConfig(32000, 4096, 32, 32, 8, 14336)) == 7_241_732_096


class TestFlops:
    def test_matches_the_flop_counter_in_a_decode_step(self):
        model, ids = make_model(), token_ids(batch=1, n=15)
        with torch.no_grad():
            _, past = model(ids[:, :14])
            with FlopCounterMode(display=False) as counter:
                model(ids[:, 14:], past)
        assert counter.get_total_flops() == forward_flops_per_token(CFG, 15)

    def test_llama3_8b_short_context_is_below_2n(self):
        flops = forward_flops_per_token(LLAMA3_8B, 1)
        assert flops == 2 * (8_030_261_248 - 128256 * 4096 - 65 * 4096) + 32 * 4 * 4096
        assert flops < 2 * 8_030_261_248

    def test_errors(self):
        with pytest.raises(ValueError):
            forward_flops_per_token(CFG, 0)
