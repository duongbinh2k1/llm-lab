import math

import pytest
import torch
from gpt import (
    GPT,
    IGNORE_INDEX,
    GPTConfig,
    count_parameters,
    generate,
    greedy,
    init_weights,
    left_pad,
    lm_loss,
    make_attention_mask,
    position_ids,
    sample,
    shift_labels,
)
from torch import nn

CFG = GPTConfig(vocab_size=37, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=72, max_seq_len=40)
UNTIED = GPTConfig(
    vocab_size=37, d_model=32, n_layers=3, n_heads=4, n_kv_heads=1, d_ff=64, max_seq_len=40, tie_embeddings=False
)
PROMPTS = [[3, 14, 15, 9, 2, 6], [5, 35], [8, 9, 7, 9]]


def make_model(cfg=CFG, seed=0, std=0.2):
    torch.manual_seed(seed)
    model = GPT(cfg).double()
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


def ref_rope(x, base):
    """x (heads, n, hd) at positions 0..n-1; pairs (i, i + hd/2) rotated by pos * base**(-2i/hd)."""
    hd = x.shape[-1]
    half = hd // 2
    freqs = torch.tensor([base ** (-2.0 * i / hd) for i in range(half)], dtype=torch.float64)
    ang = torch.arange(x.shape[1], dtype=torch.float64)[:, None] * freqs[None, :]
    c, s = torch.cos(ang), torch.sin(ang)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1)


def ref_logits(model, tokens):
    """Logits (n, V) of one unpadded sequence, written with explicit per-head loops."""
    cfg, sd = model.config, model.state_dict()
    hd = cfg.d_model // cfg.n_heads
    group = cfg.n_heads // cfg.n_kv_heads
    n = len(tokens)
    x = sd["embed.weight"][torch.tensor(tokens)]
    for layer in range(cfg.n_layers):
        p = f"blocks.{layer}."
        h = ref_rms(x, sd[p + "attn_norm.weight"], cfg.rms_eps)
        q = (h @ sd[p + "attn.q_proj.weight"].T).view(n, cfg.n_heads, hd).transpose(0, 1)
        k = (h @ sd[p + "attn.k_proj.weight"].T).view(n, cfg.n_kv_heads, hd).transpose(0, 1)
        v = (h @ sd[p + "attn.v_proj.weight"].T).view(n, cfg.n_kv_heads, hd).transpose(0, 1)
        q, k = ref_rope(q, cfg.rope_base), ref_rope(k, cfg.rope_base)
        heads = []
        for head in range(cfg.n_heads):
            scores = q[head] @ k[head // group].T / math.sqrt(hd)
            scores = scores.masked_fill(torch.ones(n, n).triu(1).bool(), float("-inf"))
            heads.append(torch.softmax(scores, dim=-1) @ v[head // group])
        x = x + torch.cat(heads, dim=-1) @ sd[p + "attn.o_proj.weight"].T
        h = ref_rms(x, sd[p + "mlp_norm.weight"], cfg.rms_eps)
        gate, up = h @ sd[p + "mlp.gate_proj.weight"].T, h @ sd[p + "mlp.up_proj.weight"].T
        x = x + (gate * torch.sigmoid(gate) * up) @ sd[p + "mlp.down_proj.weight"].T
    head_weight = sd["embed.weight"] if cfg.tie_embeddings else sd["lm_head.weight"]
    return ref_rms(x, sd["norm.weight"], cfg.rms_eps) @ head_weight.T


def ref_greedy(model, prompt, steps):
    """Greedy decoding that recomputes the whole sequence each step: no cache, no padding."""
    seq = list(prompt)
    for _ in range(steps):
        seq.append(int(ref_logits(model, seq)[-1].argmax()))
    return seq[len(prompt) :]


class CallLog:
    """Records the ids every forward of the model receives."""

    def __init__(self, model):
        self.inputs = []
        self.handle = model.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        self.inputs.append(args[0].clone())


# ---------------------------------------------------------------- structure and parameter count
def test_model_has_the_named_parts_and_no_biases():
    model = GPT(CFG)
    assert isinstance(model.embed, nn.Embedding) and isinstance(model.lm_head, nn.Linear)
    assert len(model.blocks) == CFG.n_layers and model.norm.weight.shape == (CFG.d_model,)
    assert model.embed.weight.shape == (CFG.vocab_size, CFG.d_model)
    assert all(m.bias is None for m in model.modules() if isinstance(m, nn.Linear))


def test_tied_model_shares_one_parameter_between_embedding_and_head():
    model = GPT(CFG)
    assert model.lm_head.weight is model.embed.weight
    names = [name for name, _ in model.named_parameters()]
    assert "embed.weight" in names and "lm_head.weight" not in names


def test_untied_model_has_a_separate_head():
    model = GPT(UNTIED)
    assert model.lm_head.weight is not model.embed.weight
    assert model.lm_head.weight.shape == (UNTIED.vocab_size, UNTIED.d_model)


@pytest.mark.parametrize("cfg", [CFG, UNTIED])
def test_count_parameters_matches_the_model(cfg):
    assert count_parameters(cfg) == sum(p.numel() for p in GPT(cfg).parameters())


def test_tying_saves_exactly_one_embedding_matrix():
    untied = GPTConfig(**{**CFG.__dict__, "tie_embeddings": False})
    assert count_parameters(untied) - count_parameters(CFG) == CFG.vocab_size * CFG.d_model


# ---------------------------------------------------------------- forward against the reference
@pytest.mark.parametrize("cfg", [CFG, UNTIED])
def test_forward_matches_the_reference(cfg):
    model = make_model(cfg)
    ids = token_ids(cfg)
    with torch.no_grad():
        logits, presents = model(ids)
    assert logits.shape == (2, 12, cfg.vocab_size)
    for row in range(2):
        torch.testing.assert_close(logits[row], ref_logits(model, ids[row].tolist()), rtol=0, atol=1e-10)
    assert len(presents) == cfg.n_layers
    assert presents[0][0].shape == (2, cfg.n_kv_heads, 12, cfg.d_model // cfg.n_heads)


def test_left_padded_rows_match_the_unpadded_reference():
    model = make_model()
    ids, mask = left_pad(PROMPTS, pad_id=0)
    with torch.no_grad():
        logits, _ = model(ids, attention_mask=mask)
    for row, prompt in enumerate(PROMPTS):
        real = logits[row, ids.shape[1] - len(prompt) :]
        torch.testing.assert_close(real, ref_logits(model, prompt), rtol=0, atol=1e-10)
    assert torch.isfinite(logits).all()


def test_mask_with_a_hole_uses_positions_from_the_mask():
    model = make_model()
    ids = torch.tensor([[3, 14, 15, 9, 2]])
    mask = torch.tensor([[True, False, True, True, True]])
    with torch.no_grad():
        logits, _ = model(ids, attention_mask=mask)
    torch.testing.assert_close(logits[0, mask[0]], ref_logits(model, [3, 15, 9, 2]), rtol=0, atol=1e-10)


def test_pad_token_value_does_not_change_real_logits():
    model = make_model()
    ids_a, mask = left_pad(PROMPTS, pad_id=0)
    ids_b, _ = left_pad(PROMPTS, pad_id=33)
    with torch.no_grad():
        a, _ = model(ids_a, attention_mask=mask)
        b, _ = model(ids_b, attention_mask=mask)
    torch.testing.assert_close(a[mask], b[mask], rtol=0, atol=1e-12)


def test_decode_with_cache_equals_full_forward():
    model = make_model()
    ids = token_ids(n=14)
    with torch.no_grad():
        full, _ = model(ids)
        logits, cache = model(ids[:, :5])
        steps = [logits]
        for t in range(5, 14):
            step, cache = model(ids[:, t : t + 1], past=cache)
            steps.append(step)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, rtol=0, atol=1e-10)
    assert cache[1][1].shape[2] == 14


def test_cached_decode_with_left_padding_equals_full_forward():
    model = make_model()
    ids, mask = left_pad(PROMPTS, pad_id=0)
    extra = torch.tensor([[4, 1], [2, 2], [30, 0]])
    full_ids = torch.cat([ids, extra], dim=1)
    full_mask = torch.cat([mask, torch.ones(3, 2, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        full, _ = model(full_ids, attention_mask=full_mask)
        _, cache = model(ids, attention_mask=mask)
        first, cache = model(extra[:, :1], attention_mask=full_mask[:, :-1], past=cache)
        second, _ = model(extra[:, 1:], attention_mask=full_mask, past=cache)
    torch.testing.assert_close(first[:, 0], full[:, -2], rtol=0, atol=1e-10)
    torch.testing.assert_close(second[:, 0], full[:, -1], rtol=0, atol=1e-10)


def test_final_norm_is_applied():
    model = make_model()
    ids = token_ids()
    with torch.no_grad():
        before, _ = model(ids)
        model.norm.weight.mul_(2.0)
        after, _ = model(ids)
    torch.testing.assert_close(after, 2.0 * before, rtol=1e-12, atol=1e-12)


def test_forward_rejects_too_many_positions_and_a_bad_mask():
    model = make_model()
    with pytest.raises(ValueError):
        model(token_ids(n=41))
    with torch.no_grad():
        _, cache = model(token_ids(n=40))
    with pytest.raises(ValueError):
        model(token_ids(n=1), past=cache)
    with pytest.raises(ValueError):
        model(token_ids(n=5), attention_mask=torch.ones(2, 4, dtype=torch.bool))


# ---------------------------------------------------------------- positions and masks
def test_position_ids_start_at_zero_on_the_first_real_token():
    mask = torch.tensor([[False, False, True, True, True], [True, True, True, True, True]])
    assert position_ids(mask).tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]]
    assert position_ids(mask).dtype == torch.int64


def test_position_ids_accept_integer_masks():
    assert position_ids(torch.tensor([[0, 1, 1]])).tolist() == [[0, 0, 1]]


def test_attention_mask_combines_causality_and_padding():
    mask = make_attention_mask(torch.tensor([[False, True, True]]), 3)
    assert mask.shape == (1, 1, 3, 3) and mask.dtype == torch.bool
    expected = [[True, False, False], [False, True, False], [False, True, True]]
    assert mask[0, 0].tolist() == expected  # the padded query sees only itself


def test_attention_mask_for_new_queries_after_a_cache():
    mask = make_attention_mask(torch.tensor([[True, False, True, True, True]]), 2)
    assert mask[0, 0].tolist() == [[True, False, True, True, False], [True, False, True, True, True]]


def test_attention_mask_rejects_more_queries_than_keys_or_none():
    with pytest.raises(ValueError):
        make_attention_mask(torch.ones(1, 3, dtype=torch.bool), 4)
    with pytest.raises(ValueError):
        make_attention_mask(torch.ones(1, 3, dtype=torch.bool), 0)


# ---------------------------------------------------------------- initialisation
def test_init_weights_follows_the_exact_procedure():
    model = GPT(CFG)
    torch.manual_seed(5)
    init_weights(model, std=0.05)
    torch.manual_seed(5)
    residual = 0.05 / math.sqrt(2 * CFG.n_layers)
    for name, p in model.named_parameters():
        if name.endswith("norm.weight"):
            assert torch.equal(p, torch.ones_like(p)), name
        else:
            std = residual if name.endswith(("o_proj.weight", "down_proj.weight")) else 0.05
            assert torch.equal(p, torch.empty_like(p).normal_(0.0, std)), name


def test_init_scales_and_tied_embedding_std():
    cfg = GPTConfig(vocab_size=257, d_model=128, n_layers=8, n_heads=4, n_kv_heads=2, d_ff=344, max_seq_len=16)
    torch.manual_seed(0)
    model = GPT(cfg)
    init_weights(model)
    assert abs(model.embed.weight.std().item() - 0.02) < 0.001
    assert abs(model.blocks[3].mlp.down_proj.weight.std().item() - 0.005) < 0.0003
    assert abs(model.blocks[0].attn.q_proj.weight.std().item() - 0.02) < 0.001


def test_loss_at_initialisation_is_close_to_log_vocab():
    cfg = GPTConfig(vocab_size=257, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=172, max_seq_len=64)
    torch.manual_seed(0)
    model = GPT(cfg)
    init_weights(model)
    ids = torch.randint(0, 256, (8, 64), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        loss = lm_loss(model(ids)[0], shift_labels(ids)).item()
    assert abs(loss - math.log(257)) < 0.03


# ---------------------------------------------------------------- labels and loss
def test_shift_labels_without_mask():
    ids = torch.tensor([[5, 6, 7, 8]])
    assert shift_labels(ids).tolist() == [[6, 7, 8, IGNORE_INDEX]]


def test_shift_labels_needs_both_slots_real():
    ids = torch.tensor([[0, 0, 4, 5, 6], [7, 8, 9, 0, 0]])
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    assert shift_labels(ids, mask, ignore_index=-1).tolist() == [[-1, -1, 5, 6, -1], [8, 9, -1, -1, -1]]


def test_shift_labels_returns_a_new_tensor_and_keeps_inputs():
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[True, True, True]])
    labels = shift_labels(ids, mask)
    labels[0, 0] = 99
    assert ids.tolist() == [[1, 2, 3]] and mask.all()
    with pytest.raises(ValueError):
        shift_labels(ids, torch.ones(1, 2, dtype=torch.bool))


def test_lm_loss_is_the_mean_over_counted_positions():
    logits = torch.randn(2, 4, 6, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    labels = torch.tensor([[1, IGNORE_INDEX, 5, 0], [IGNORE_INDEX, 2, IGNORE_INDEX, IGNORE_INDEX]])
    terms = [
        -torch.log_softmax(logits[b, t], -1)[labels[b, t]]
        for b in range(2)
        for t in range(4)
        if labels[b, t] != IGNORE_INDEX
    ]
    torch.testing.assert_close(lm_loss(logits, labels), torch.stack(terms).mean(), rtol=0, atol=1e-12)


def test_lm_loss_keeps_the_graph_and_widens_low_precision():
    logits = torch.randn(1, 3, 5, dtype=torch.bfloat16, requires_grad=True)
    loss = lm_loss(logits, torch.tensor([[1, 2, IGNORE_INDEX]]))
    assert loss.dtype == torch.float32 and loss.ndim == 0
    loss.backward()
    assert logits.grad is not None and logits.grad[0, 2].abs().sum() == 0


def test_lm_loss_errors():
    with pytest.raises(ValueError):
        lm_loss(torch.zeros(1, 3, 5), torch.full((1, 3), IGNORE_INDEX))
    with pytest.raises(ValueError):
        lm_loss(torch.zeros(1, 3, 5), torch.zeros(1, 4, dtype=torch.long))


def test_model_loss_matches_the_reference_on_a_padded_batch():
    model = make_model()
    ids, mask = left_pad(PROMPTS, pad_id=0)
    loss = lm_loss(model(ids, attention_mask=mask)[0], shift_labels(ids, mask))
    terms = []
    for prompt in PROMPTS:
        logp = torch.log_softmax(ref_logits(model, prompt), -1)
        terms += [-logp[t, prompt[t + 1]] for t in range(len(prompt) - 1)]
    torch.testing.assert_close(loss, torch.stack(terms).mean(), rtol=0, atol=1e-10)


# ---------------------------------------------------------------- padding, choosers
def test_left_pad_right_aligns_prompts():
    ids, mask = left_pad([[1, 2, 3], [4]], pad_id=9)
    assert ids.tolist() == [[1, 2, 3], [9, 9, 4]] and ids.dtype == torch.int64
    assert mask.tolist() == [[True, True, True], [False, False, True]]
    with pytest.raises(ValueError):
        left_pad([[1], []], pad_id=0)
    with pytest.raises(ValueError):
        left_pad([], pad_id=0)


def test_greedy_breaks_ties_to_the_lowest_id():
    assert greedy(torch.tensor([[0.0, 2.0, 2.0], [1.0, 0.0, 1.0]])).tolist() == [1, 0]


def test_sample_follows_softmax_and_the_generator():
    logits = torch.tensor([[0.0, math.log(3.0), float("-inf")]]).expand(20000, 3)
    draws = sample(logits, torch.Generator().manual_seed(0))
    assert draws.shape == (20000,) and (draws != 2).all()
    assert abs((draws == 1).double().mean().item() - 0.75) < 0.01
    again = sample(logits, torch.Generator().manual_seed(0))
    assert torch.equal(draws, again)
    with pytest.raises(ValueError):
        sample(logits, torch.Generator(), temperature=0.0)


def test_sample_temperature_divides_the_logits():
    logits = torch.tensor([[0.0, math.log(3.0)]]).expand(20000, 2)
    draws = sample(logits, torch.Generator().manual_seed(1), temperature=0.5)
    assert abs((draws == 1).double().mean().item() - 0.9) < 0.01  # 9 : 1 after dividing by 0.5


# ---------------------------------------------------------------- generation
def test_greedy_generation_matches_recomputing_without_cache():
    model = make_model()
    out = generate(model, [PROMPTS[0]], max_new_tokens=8)
    assert out == [ref_greedy(model, PROMPTS[0], 8)]


def test_batched_generation_equals_one_prompt_at_a_time():
    model = make_model(UNTIED)
    batched = generate(model, PROMPTS, max_new_tokens=7, pad_id=0)
    single = [generate(model, [p], max_new_tokens=7)[0] for p in PROMPTS]
    assert batched == single
    assert batched == [ref_greedy(model, p, 7) for p in PROMPTS]


def test_one_prefill_then_one_token_per_forward():
    model = make_model()
    log = CallLog(model)
    out = generate(model, PROMPTS, max_new_tokens=5)
    assert [len(o) for o in out] == [5, 5, 5]
    assert [tuple(x.shape) for x in log.inputs] == [(3, 6)] + [(3, 1)] * 4


def test_eos_finishes_a_row_and_its_later_inputs_are_padding():
    model = make_model()
    free = generate(model, PROMPTS, max_new_tokens=6)
    eos = free[1][1]  # second token of row 1 becomes the end-of-sequence token
    log = CallLog(model)
    out = generate(model, PROMPTS, max_new_tokens=6, eos_id=eos, pad_id=36)
    assert out[1] == free[1][: free[1].index(eos) + 1]
    finished_at = len(out[1])
    for step_input in log.inputs[1 + finished_at :]:
        assert step_input[1, 0].item() == 36


def test_generation_stops_when_every_row_is_finished():
    model = make_model()
    log = CallLog(model)
    out = generate(model, PROMPTS, max_new_tokens=9, choose=lambda logits: torch.full((logits.shape[0],), 7), eos_id=7)
    assert out == [[7], [7], [7]]
    assert len(log.inputs) == 1


def test_chooser_receives_last_slot_logits():
    model = make_model()
    seen = []

    def choose(logits):
        seen.append(logits.clone())
        return torch.zeros(logits.shape[0], dtype=torch.long)

    generate(model, PROMPTS, max_new_tokens=2, choose=choose)
    ids, mask = left_pad(PROMPTS, pad_id=0)
    with torch.no_grad():
        logits, _ = model(ids, attention_mask=mask)
    assert seen[0].shape == (3, CFG.vocab_size)
    torch.testing.assert_close(seen[0], logits[:, -1], rtol=0, atol=1e-12)


def test_sampled_generation_is_reproducible_with_a_seeded_generator():
    model = make_model()

    def run(seed):
        g = torch.Generator().manual_seed(seed)
        return generate(model, PROMPTS, max_new_tokens=10, choose=lambda logits: sample(logits, g))

    assert run(4) == run(4)
    assert run(4) != run(5)


def test_generate_restores_mode_and_keeps_prompts():
    model = make_model()
    model.train()
    prompts = [list(p) for p in PROMPTS]
    generate(model, prompts, max_new_tokens=3)
    assert model.training and prompts == PROMPTS
    model.eval()
    generate(model, prompts, max_new_tokens=3)
    assert not model.training


def test_generate_runs_every_forward_in_eval_mode():
    model = make_model()
    model.train()
    modes = []
    model.register_forward_pre_hook(lambda m, a: modes.append(m.training))
    generate(model, PROMPTS, max_new_tokens=3)
    assert modes and not any(modes) and model.training


def test_generate_errors():
    model = make_model()
    with pytest.raises(ValueError):
        generate(model, PROMPTS, max_new_tokens=0)
    with pytest.raises(ValueError):
        generate(model, PROMPTS, max_new_tokens=35)  # 6 padded prompt slots + 35 > 40
    assert len(generate(model, PROMPTS, max_new_tokens=34)[0]) == 34
    for prompts, pad_id in [([[1, 37]], 0), ([[1, -1]], 0), (PROMPTS, 37), (PROMPTS, -1)]:
        with pytest.raises(ValueError):
            generate(model, prompts, max_new_tokens=2, pad_id=pad_id)
