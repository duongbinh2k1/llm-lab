import math
from dataclasses import replace

import pytest
import torch
from seq2seq import (
    IGNORE_INDEX,
    DecoderLayer,
    Seq2Seq,
    Seq2SeqConfig,
    cache_bytes,
    greedy_decode,
    random_spans_noise_mask,
    seq2seq_loss,
    shift_right,
    span_corruption,
)

CFG = Seq2SeqConfig(
    vocab_size=29, d_model=24, n_heads=3, d_ff=40, n_enc_layers=2, n_dec_layers=2, max_src_len=16, max_tgt_len=12
)


def make_model(cfg=CFG, seed=0, std=0.35):
    torch.manual_seed(seed)
    model = Seq2Seq(cfg).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1 + 0.3 * torch.randn(p.shape, dtype=p.dtype))
            else:
                p.normal_(0, std)
    return model.eval()


def rand_ids(batch, n, seed=1, low=2):
    return torch.randint(low, CFG.vocab_size, (batch, n), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- independent reference (one row, no cache)
def ref_rms(x, w, eps):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * w


def ref_mha(sd, p, xq, xkv, allowed, cfg):
    hd = cfg.d_model // cfg.n_heads
    q, k, v = xq @ sd[p + "q_proj.weight"].T, xkv @ sd[p + "k_proj.weight"].T, xkv @ sd[p + "v_proj.weight"].T
    heads = []
    for h in range(cfg.n_heads):
        sl = slice(h * hd, (h + 1) * hd)
        s = (q[:, sl] @ k[:, sl].T / math.sqrt(hd)).masked_fill(~allowed, float("-inf"))
        heads.append(torch.softmax(s, -1) @ v[:, sl])
    return torch.cat(heads, -1) @ sd[p + "o_proj.weight"].T


def ref_mlp(sd, p, x):
    return torch.relu(x @ sd[p + "up.weight"].T) @ sd[p + "down.weight"].T


def ref_encode(model, src, keep):
    cfg, sd = model.config, model.state_dict()
    n = len(src)
    x = sd["embed.weight"][src] + sd["src_pos.weight"][:n]
    for i in range(cfg.n_enc_layers):
        p = f"enc_layers.{i}."
        h = ref_rms(x, sd[p + "attn_norm.weight"], cfg.rms_eps)
        x = x + ref_mha(sd, p + "attn.", h, h, keep[None, :].expand(n, n), cfg)
        x = x + ref_mlp(sd, p + "mlp.", ref_rms(x, sd[p + "mlp_norm.weight"], cfg.rms_eps))
    return ref_rms(x, sd["enc_norm.weight"], cfg.rms_eps)


def ref_logits(model, src, tgt, keep=None):
    """Logits (n_tgt, V) of one row: src (n_enc,), tgt (n_tgt,), keep (n_enc,) bool."""
    cfg, sd = model.config, model.state_dict()
    keep = torch.ones(len(src), dtype=torch.bool) if keep is None else keep.bool()
    mem = ref_encode(model, src, keep)
    n = len(tgt)
    x = sd["embed.weight"][tgt] + sd["tgt_pos.weight"][:n]
    causal = torch.ones(n, n).tril().bool()
    for i in range(cfg.n_dec_layers):
        p = f"dec_layers.{i}."
        h = ref_rms(x, sd[p + "self_norm.weight"], cfg.rms_eps)
        x = x + ref_mha(sd, p + "self_attn.", h, h, causal, cfg)
        h = ref_rms(x, sd[p + "cross_norm.weight"], cfg.rms_eps)
        x = x + ref_mha(sd, p + "cross_attn.", h, mem, keep[None, :].expand(n, len(src)), cfg)
        x = x + ref_mlp(sd, p + "mlp.", ref_rms(x, sd[p + "mlp_norm.weight"], cfg.rms_eps))
    return ref_rms(x, sd["dec_norm.weight"], cfg.rms_eps) @ sd["lm_head.weight"].T


def ref_greedy(model, src, steps, keep=None):
    cfg = model.config
    seq = [cfg.start_id]
    for _ in range(steps):
        tok = int(ref_logits(model, src, torch.tensor(seq), keep)[-1].argmax())
        seq.append(tok)
        if tok == cfg.eos_id:
            break
    return seq[1:]


def ref_noise_mask(length, gen, density=0.15, mean=3.0):
    num_noise = min(max(round(length * density), 1), length - 1)
    spans = max(round(num_noise / mean), 1)

    def seg(m, s):
        flags = (torch.arange(m - 1) < s - 1).long()[torch.randperm(m - 1, generator=gen)]
        return torch.bincount(torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), flags]), 0), minlength=s)

    noise, keep = seg(num_noise, spans), seg(length - num_noise, spans)
    out = []
    for a, b in zip(keep.tolist(), noise.tolist()):
        out += [False] * a + [True] * b
    return torch.tensor(out)


class CallCount:
    def __init__(self, module):
        self.n = 0
        module.register_forward_hook(self._hook)

    def _hook(self, *args):
        self.n += 1


# ---------------------------------------------------------------- encoder
def test_encode_matches_reference_with_padding():
    model = make_model()
    src = rand_ids(2, 9)
    mask = torch.tensor([[1] * 9, [1] * 6 + [0] * 3]).bool()
    out = model.encode(src, mask)
    for r in range(2):
        assert torch.allclose(out[r], ref_encode(model, src[r], mask[r]), atol=1e-10)


def test_encoder_is_bidirectional_and_ignores_padding_values():
    model = make_model()
    src = rand_ids(1, 8, seed=2)
    later = src.clone()
    later[0, -1] = 2 if src[0, -1] != 2 else 3
    assert not torch.allclose(model.encode(src)[0, 0], model.encode(later)[0, 0], atol=1e-8)
    mask = torch.tensor([[True] * 5 + [False] * 3])
    assert torch.allclose(model.encode(src, mask)[:, :5], model.encode(later, mask)[:, :5], atol=1e-12)


def test_encode_errors():
    model = make_model()
    with pytest.raises(ValueError):
        model.encode(rand_ids(1, CFG.max_src_len + 1))
    with pytest.raises(ValueError):
        model.encode(rand_ids(2, 4), torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]]).bool())
    with pytest.raises(ValueError):
        model.encode(torch.tensor([3, 4, 5]))


# ---------------------------------------------------------------- decoder layer and cross-attention
def test_project_memory_uses_the_cross_attention_projections():
    model = make_model()
    layer = model.dec_layers[1]
    mem = torch.randn(2, 5, CFG.d_model, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    k, v = layer.project_memory(mem)
    hd = CFG.d_model // CFG.n_heads
    assert k.shape == v.shape == (2, CFG.n_heads, 5, hd)
    exp_k = (mem @ layer.cross_attn.k_proj.weight.T).view(2, 5, CFG.n_heads, hd).transpose(1, 2)
    exp_v = (mem @ layer.cross_attn.v_proj.weight.T).view(2, 5, CFG.n_heads, hd).transpose(1, 2)
    assert torch.allclose(k, exp_k) and torch.allclose(v, exp_v)


def test_decoder_layer_returns_the_grown_self_cache():
    torch.manual_seed(4)
    layer = DecoderLayer(CFG).double()
    x = torch.randn(1, 3, CFG.d_model, dtype=torch.float64)
    mem = torch.randn(1, 6, CFG.d_model, dtype=torch.float64)
    cross = layer.project_memory(mem)
    full_mask = torch.ones(3, 3).tril().bool()[None, None]
    cmask = torch.ones(1, 1, 1, 6, dtype=torch.bool)
    full, (k, v) = layer(x, full_mask, None, cross, cmask)
    assert k.shape[2] == 3 and v.shape[2] == 3
    first, past = layer(x[:, :2], full_mask[..., :2, :2], None, cross, cmask)
    last, (k2, v2) = layer(x[:, 2:], full_mask[..., 2:, :], past, cross, cmask)
    assert torch.allclose(torch.cat([first, last], 1), full, atol=1e-12)
    assert torch.allclose(k2, k) and torch.allclose(v2, v)


def test_forward_matches_reference():
    model = make_model(seed=1)
    src = rand_ids(2, 10, seed=5)
    mask = torch.tensor([[1] * 10, [1] * 7 + [0] * 3]).bool()
    tgt = rand_ids(2, 6, seed=6, low=0)
    logits = model(src, tgt, mask)
    assert logits.shape == (2, 6, CFG.vocab_size)
    for r in range(2):
        assert torch.allclose(logits[r], ref_logits(model, src[r], tgt[r], mask[r]), atol=1e-9)


def test_decoder_is_causal_but_sees_the_whole_source():
    model = make_model()
    src = rand_ids(1, 7, seed=7)
    tgt = rand_ids(1, 5, seed=8, low=0)
    other_tgt = tgt.clone()
    other_tgt[0, -1] = (tgt[0, -1] + 1) % CFG.vocab_size
    assert torch.allclose(model(src, tgt)[:, :-1], model(src, other_tgt)[:, :-1], atol=1e-12)
    other_src = src.clone()
    other_src[0, -1] = 2 if src[0, -1] != 2 else 3
    assert not torch.allclose(model(src, tgt)[:, 0], model(other_src, tgt)[:, 0], atol=1e-8)


def test_source_padding_does_not_change_the_decoder():
    model = make_model()
    src = rand_ids(1, 6, seed=9)
    tgt = rand_ids(1, 4, seed=10, low=0)
    padded = torch.cat([src, torch.full((1, 4), CFG.pad_id)], 1)
    mask = torch.tensor([[True] * 6 + [False] * 4])
    assert torch.allclose(model(padded, tgt, mask), model(src, tgt), atol=1e-10)


def test_incremental_decode_equals_one_full_decode():
    model = make_model(seed=2)
    src = rand_ids(2, 9, seed=11)
    mask = torch.tensor([[1] * 9, [1] * 5 + [0] * 4]).bool()
    tgt = rand_ids(2, 7, seed=12, low=0)
    full = model(src, tgt, mask)
    cross = model.cross_cache(model.encode(src, mask))
    past, steps = None, []
    for t in range(7):
        logits, past = model.decode(tgt[:, t : t + 1], cross, mask, past)
        assert all(k.shape[2] == t + 1 for k, _ in past)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-10)


def test_decode_with_a_prefix_then_one_token():
    model = make_model(seed=3)
    src = rand_ids(1, 5, seed=13)
    tgt = rand_ids(1, 6, seed=14, low=0)
    cross = model.cross_cache(model.encode(src))
    first, past = model.decode(tgt[:, :4], cross, None)
    rest, _ = model.decode(tgt[:, 4:], cross, None, past)
    assert torch.allclose(torch.cat([first, rest], 1), model(src, tgt), atol=1e-10)


def test_cross_cache_has_one_entry_per_layer_with_encoder_length():
    model = make_model()
    cross = model.cross_cache(model.encode(rand_ids(3, 8)))
    assert len(cross) == CFG.n_dec_layers
    assert all(k.shape == (3, CFG.n_heads, 8, CFG.d_model // CFG.n_heads) for k, _ in cross)


def test_decode_errors():
    model = make_model()
    src = rand_ids(1, 5)
    cross = model.cross_cache(model.encode(src))
    with pytest.raises(ValueError):
        model.decode(rand_ids(1, CFG.max_tgt_len + 1, low=0), cross)
    _, past = model.decode(rand_ids(1, CFG.max_tgt_len, low=0), cross)
    with pytest.raises(ValueError):
        model.decode(rand_ids(1, 1, low=0), cross, None, past)
    with pytest.raises(ValueError):
        model.decode(rand_ids(1, 2, low=0), cross[:1])


# ---------------------------------------------------------------- teacher forcing
def test_shift_right_like_t5():
    labels = torch.tensor([[5, 6, 7, 1], [8, 1, -100, -100]])
    before = labels.clone()
    out = shift_right(labels, start_id=0, pad_id=0)
    assert out.tolist() == [[0, 5, 6, 7], [0, 8, 1, 0]]
    assert torch.equal(labels, before)
    assert shift_right(torch.tensor([[4, -100]]), start_id=3, pad_id=9).tolist() == [[3, 4]]
    with pytest.raises(ValueError):
        shift_right(torch.tensor([1, 2]), 0, 0)


def test_seq2seq_loss_against_manual_terms():
    logits = torch.randn(2, 3, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    labels = torch.tensor([[2, 5, 1], [4, -100, -100]])
    terms = [
        -torch.log_softmax(logits[b, t], -1)[labels[b, t]] for b in range(2) for t in range(3) if labels[b, t] >= 0
    ]
    assert torch.allclose(seq2seq_loss(logits, labels), torch.stack(terms).mean(), atol=1e-12)


def test_seq2seq_loss_dtype_graph_and_errors():
    logits = torch.randn(1, 3, 6).to(torch.float16).requires_grad_()
    loss = seq2seq_loss(logits, torch.tensor([[1, 2, -100]]))
    assert loss.dtype == torch.float32 and loss.dim() == 0
    loss.backward()
    assert logits.grad is not None
    with pytest.raises(ValueError):
        seq2seq_loss(torch.zeros(1, 2, 4), torch.full((1, 2), IGNORE_INDEX))
    with pytest.raises(ValueError):
        seq2seq_loss(torch.zeros(1, 2, 4), torch.zeros(1, 3, dtype=torch.long))


def test_teacher_forcing_loss_at_init_is_close_to_ln_v():
    torch.manual_seed(0)
    model = Seq2Seq(CFG)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.02)
    labels = rand_ids(4, 8, seed=15, low=0)
    loss = seq2seq_loss(model(rand_ids(4, 10), shift_right(labels, 0, 0)), labels)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.1


# ---------------------------------------------------------------- span corruption
@pytest.mark.parametrize(("length", "seed"), [(20, 0), (57, 1), (141, 2), (568, 3)])
def test_noise_mask_follows_the_t5_procedure(length, seed):
    got = random_spans_noise_mask(length, torch.Generator().manual_seed(seed))
    assert got.dtype == torch.bool
    assert torch.equal(got, ref_noise_mask(length, torch.Generator().manual_seed(seed)))


def test_noise_mask_counts_for_568_tokens():
    mask = random_spans_noise_mask(568, torch.Generator().manual_seed(0))
    starts = int((mask[1:] & ~mask[:-1]).sum()) + int(mask[0])
    assert int(mask.sum()) == 85 and starts == 28
    assert not bool(mask[0]) and bool(mask[-1])


def test_noise_mask_density_and_mean_span_arguments():
    mask = random_spans_noise_mask(100, torch.Generator().manual_seed(1), noise_density=0.5, mean_span_length=5.0)
    starts = int((mask[1:] & ~mask[:-1]).sum()) + int(mask[0])
    assert int(mask.sum()) == 50 and starts == 10


def test_noise_mask_errors():
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        random_spans_noise_mask(1, g)
    with pytest.raises(ValueError):
        random_spans_noise_mask(10, g, noise_density=1.0)
    with pytest.raises(ValueError):
        random_spans_noise_mask(10, g, noise_density=0.9, mean_span_length=1.0)


def test_span_corruption_paper_example():
    words = ["Thank", "you", "for", "inviting", "me", "to", "your", "party", "last", "week", "."]
    vocab = {w: i + 10 for i, w in enumerate(words)}
    tokens = [vocab[w] for w in words]
    noise = [w in ("for", "inviting", "last") for w in words]
    inputs, targets = span_corruption(tokens, noise, first_sentinel=99, eos_id=1)
    t = [vocab[w] for w in ["Thank", "you", "me", "to", "your", "party", "week", "."]]
    assert inputs == t[:2] + [99] + t[2:6] + [98] + t[6:] + [1]
    assert targets == [99, vocab["for"], vocab["inviting"], 98, vocab["last"], 97, 1]


def test_span_corruption_when_the_mask_starts_with_noise():
    inputs, targets = span_corruption([5, 6, 7, 8, 9], torch.tensor([True, False, False, True, True]), 50, 1)
    assert inputs == [50, 6, 7, 49, 1]
    assert targets == [5, 50, 8, 9, 1]


def test_span_corruption_lengths_match_the_t5_helper():
    mask = random_spans_noise_mask(568, torch.Generator().manual_seed(4))
    inputs, targets = span_corruption(list(range(100, 668)), mask, 32099, 1)
    assert len(inputs) == 512 and len(targets) == 114


def test_inputs_and_targets_together_restore_the_text():
    tokens = list(range(200, 260))
    mask = random_spans_noise_mask(len(tokens), torch.Generator().manual_seed(5))
    inputs, targets = span_corruption(tokens, mask, first_sentinel=999, eos_id=1)
    spans, current = {}, None
    for tok in targets[:-1]:
        if tok > 900:
            current = tok
            spans[current] = []
        else:
            spans[current].append(tok)
    restored = []
    for tok in inputs[:-1]:
        restored += spans[tok] if tok > 900 else [tok]
    assert restored == tokens


def test_span_corruption_errors_and_no_mutation():
    tokens = [3, 4, 5]
    mask = [False, True, False]
    span_corruption(tokens, mask, 50, 1)
    assert tokens == [3, 4, 5] and mask == [False, True, False]
    with pytest.raises(ValueError):
        span_corruption([], [], 50, 1)
    with pytest.raises(ValueError):
        span_corruption([3, 4], [True], 50, 1)


# ---------------------------------------------------------------- greedy decoding with the two caches
def test_greedy_matches_recomputation_without_cache():
    model = make_model(seed=4)
    src = rand_ids(3, 8, seed=16)
    mask = torch.tensor([[1] * 8, [1] * 5 + [0] * 3, [1] * 2 + [0] * 6]).bool()
    out = greedy_decode(model, src, mask, 9)
    for r in range(3):
        assert out[r] == ref_greedy(model, src[r][mask[r]], 9)


def test_cross_keys_and_values_are_projected_once():
    model = make_model(seed=5)
    k_calls = [CallCount(layer.cross_attn.k_proj) for layer in model.dec_layers]
    v_calls = [CallCount(layer.cross_attn.v_proj) for layer in model.dec_layers]
    q_calls = CallCount(model.dec_layers[0].cross_attn.q_proj)
    enc_calls = CallCount(model.enc_layers[0])
    out = greedy_decode(model, rand_ids(2, 6, seed=17), None, 8)
    assert [c.n for c in k_calls] == [1] * CFG.n_dec_layers and [c.n for c in v_calls] == [1] * CFG.n_dec_layers
    assert enc_calls.n == 1
    assert q_calls.n == max(len(o) for o in out)  # one decoder forward per token, none after the last


def test_each_decode_step_feeds_one_token():
    model = make_model(seed=6)
    widths = []
    model.dec_layers[0].register_forward_pre_hook(
        lambda m, args, kwargs: widths.append((args[0] if args else kwargs["x"]).shape[1]), with_kwargs=True
    )
    greedy_decode(model, rand_ids(2, 5, seed=18), None, 6)
    assert widths == [1] * len(widths) and len(widths) >= 1


def test_greedy_stops_at_eos_and_pads_finished_rows():
    model = make_model(seed=7)
    src = rand_ids(2, 7, seed=19)
    free = [ref_greedy(model, src[r], 8) for r in range(2)]
    eos = free[0][2]
    cfg = replace(CFG, eos_id=eos)
    stopped = Seq2Seq(cfg).double().eval()
    stopped.load_state_dict(model.state_dict())
    out = greedy_decode(stopped, src, None, 8)
    for r in range(2):
        expected = free[r][: free[r].index(eos) + 1] if eos in free[r] else free[r]
        assert out[r] == expected
    assert out[0][-1] == eos and len(out[0]) <= 3


def test_greedy_stops_when_every_row_has_finished_and_feeds_pad():
    model = make_model(seed=7)
    src = rand_ids(2, 7, seed=19)
    free = [ref_greedy(model, src[r], 8) for r in range(2)]
    assert free[0][0] == free[1][0]  # fixture check: both rows start with the same token
    cfg = replace(CFG, eos_id=free[0][0])
    stopped = Seq2Seq(cfg).double().eval()
    stopped.load_state_dict(model.state_dict())
    q_calls = CallCount(stopped.dec_layers[0].cross_attn.q_proj)
    assert greedy_decode(stopped, src, None, 8) == [[cfg.eos_id], [cfg.eos_id]]
    assert q_calls.n == 1  # every row finished after the first token: no further decoder forward
    eos = free[0][2]
    cfg = replace(CFG, eos_id=eos)
    stopped = Seq2Seq(cfg).double().eval()
    stopped.load_state_dict(model.state_dict())
    fed = []
    stopped.embed.register_forward_pre_hook(lambda m, args: fed.append(args[0][:, 0].tolist()))
    out = greedy_decode(stopped, src, None, 8)
    steps = fed[2:]  # fed[0] is the source, fed[1] the start token; steps[t] is the token chosen at step t
    assert out[0][-1] == eos and len(out[1]) > len(out[0])
    assert len(steps) > len(out[0]) and all(f[0] == cfg.pad_id for f in steps[len(out[0]) :])


def test_greedy_restores_mode_and_validates():
    model = make_model()
    model.train()
    greedy_decode(model, rand_ids(1, 4), None, 2)
    assert model.training
    with pytest.raises(ValueError):
        greedy_decode(model, rand_ids(1, 4), None, 0)
    with pytest.raises(ValueError):
        greedy_decode(model, rand_ids(1, 4), None, CFG.max_tgt_len + 1)


def test_greedy_batch_equals_rows_alone():
    model = make_model(seed=8)
    src = rand_ids(2, 9, seed=20)
    mask = torch.tensor([[1] * 9, [1] * 4 + [0] * 5]).bool()
    together = greedy_decode(model, src, mask, 7)
    assert together[1] == greedy_decode(model, src[1:, :4], None, 7)[0]
    assert together[0] == greedy_decode(model, src[:1], None, 7)[0]


# ---------------------------------------------------------------- cache sizes
def test_cache_bytes_whisper_tiny_shape():
    tiny = Seq2SeqConfig(
        vocab_size=51865, d_model=384, n_heads=6, d_ff=1536, n_enc_layers=4, n_dec_layers=4, max_src_len=1500,
        max_tgt_len=448,
    )  # fmt: skip
    size = cache_bytes(tiny, n_enc=1500, n_dec=448, bytes_per_value=2)
    assert size.cross_bytes == 2 * 4 * 1500 * 384 * 2 == 9_216_000
    assert size.self_bytes == 2 * 4 * 448 * 384 * 2 == 2_752_512


def test_cache_bytes_scales_with_batch_and_lengths():
    a = cache_bytes(CFG, 10, 3, 4)
    b = cache_bytes(CFG, 10, 6, 4, batch=3)
    assert b.cross_bytes == 3 * a.cross_bytes and b.self_bytes == 6 * a.self_bytes
    assert a.cross_bytes == 2 * CFG.n_dec_layers * 10 * CFG.d_model * 4
    with pytest.raises(ValueError):
        cache_bytes(CFG, -1, 3, 2)
