import math

import pytest
import torch
import torch.nn.functional as F
from encoder import (
    IGNORE_INDEX,
    Encoder,
    EncoderConfig,
    build_inputs,
    cls_pool,
    cross_encoder_scores,
    embed,
    init_bert_weights,
    key_padding_mask,
    last_token_pool,
    mask_tokens,
    mean_pool,
    mlm_loss,
    retrieve_then_rerank,
    right_pad,
)
from torch import nn

CFG = EncoderConfig(vocab_size=41, d_model=24, n_layers=2, n_heads=3, d_ff=40, max_positions=20)


def make_model(seed=0, std=0.3):
    torch.manual_seed(seed)
    model = Encoder(CFG).double()
    init_bert_weights(model, std=std)
    with torch.no_grad():  # non-trivial LayerNorm parameters and biases so that a skipped one is visible
        for name, p in model.named_parameters():
            if "norm" in name or name.endswith("bias"):
                p.add_(0.2 * torch.randn(p.shape, dtype=p.dtype))
    return model.eval()


def rand_ids(batch, n, seed=1, low=4):
    return torch.randint(low, CFG.vocab_size, (batch, n), generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- independent reference from the state_dict
def ref_ln(x, w, b, eps):
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def ref_hidden(model, ids, types=None, mask=None):
    """One row at a time, per-head loops, padded keys removed by -inf."""
    cfg, sd = model.config, model.state_dict()
    out = []
    for r in range(ids.shape[0]):
        n = ids.shape[1]
        t = torch.zeros(n, dtype=torch.long) if types is None else types[r]
        keep = torch.ones(n, dtype=torch.bool) if mask is None else mask[r].bool()
        x = sd["tok_embed.weight"][ids[r]] + sd["type_embed.weight"][t] + sd["pos_embed.weight"][:n]
        x = ref_ln(x, sd["embed_norm.weight"], sd["embed_norm.bias"], cfg.ln_eps)
        hd = cfg.d_model // cfg.n_heads
        for i in range(cfg.n_layers):
            p = f"layers.{i}."

            def lin(h, name, p=p):
                return h @ sd[p + name + ".weight"].T + sd[p + name + ".bias"]

            q, k, v = lin(x, "q_proj"), lin(x, "k_proj"), lin(x, "v_proj")
            heads = []
            for h in range(cfg.n_heads):
                sl = slice(h * hd, (h + 1) * hd)
                s = q[:, sl] @ k[:, sl].T / math.sqrt(hd)
                s = s.masked_fill(~keep[None, :], float("-inf"))
                heads.append(torch.softmax(s, -1) @ v[:, sl])
            x = ref_ln(
                x + lin(torch.cat(heads, -1), "o_proj"),
                sd[p + "attn_norm.weight"],
                sd[p + "attn_norm.bias"],
                cfg.ln_eps,
            )
            u = lin(x, "up")
            g = 0.5 * u * (1 + torch.erf(u / math.sqrt(2)))
            x = ref_ln(x + lin(g, "down"), sd[p + "mlp_norm.weight"], sd[p + "mlp_norm.bias"], cfg.ln_eps)
        out.append(x)
    return torch.stack(out)


def ref_mask_tokens(ids, special, vocab, mask_id, gen, p=0.15, pm=0.8, pr=0.1):
    """The draw sequence of DataCollatorForLanguageModeling.torch_mask_tokens."""
    inputs, labels = ids.clone(), ids.clone()
    prob = torch.full(ids.shape, p)
    prob[special] = 0.0
    sel = torch.bernoulli(prob, generator=gen).bool()
    labels[~sel] = -100
    rep = torch.bernoulli(torch.full(ids.shape, pm), generator=gen).bool() & sel
    inputs[rep] = mask_id
    if pm == 1 or pr == 0:
        return inputs, labels
    rnd = torch.bernoulli(torch.full(ids.shape, pr / (1 - pm)), generator=gen).bool() & sel & ~rep
    words = torch.randint(vocab, ids.shape, dtype=torch.long, generator=gen)
    inputs[rnd] = words[rnd]
    return inputs, labels


class ForwardLog:
    """Shapes of the ids of every model call, positional or keyword."""

    def __init__(self, model):
        self.shapes = []
        model.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        ids = args[0] if args else kwargs["ids"]
        self.shapes.append(tuple(ids.shape))


# ---------------------------------------------------------------- key_padding_mask
def test_key_padding_mask_is_bool_and_broadcasts_over_queries():
    m = key_padding_mask(torch.tensor([[1, 1, 0], [1, 1, 1]]))
    assert m.dtype == torch.bool and m.shape == (2, 1, 1, 3)
    assert m[0, 0, 0].tolist() == [True, True, False] and bool(m[1].all())


def test_key_padding_mask_errors():
    with pytest.raises(ValueError):
        key_padding_mask(torch.ones(3, dtype=torch.bool))
    with pytest.raises(ValueError):
        key_padding_mask(torch.tensor([[True, True], [False, False]]))


# ---------------------------------------------------------------- encoder forward
def test_forward_matches_reference_without_padding():
    model = make_model()
    ids = rand_ids(2, 9)
    assert torch.allclose(model(ids), ref_hidden(model, ids), atol=1e-10)


def test_forward_matches_reference_with_types_and_padding():
    model = make_model(seed=3)
    ids = rand_ids(3, 11, seed=4)
    types = torch.tensor([[0] * 5 + [1] * 6, [0] * 11, [0] * 3 + [1] * 8])
    mask = torch.tensor([[1] * 11, [1] * 7 + [0] * 4, [1] * 9 + [0] * 2]).bool()
    assert torch.allclose(model(ids, types, mask), ref_hidden(model, ids, types, mask), atol=1e-10)


def test_padded_row_equals_the_row_alone():
    model = make_model(seed=5)
    ids = rand_ids(1, 6, seed=6)
    padded = torch.cat([ids, torch.zeros(1, 5, dtype=torch.long)], 1)
    mask = torch.tensor([[True] * 6 + [False] * 5])
    alone = model(ids)
    together = model(padded, None, mask)
    assert torch.allclose(together[:, :6], alone, atol=1e-10)


def test_values_at_padded_slots_do_not_leak():
    model = make_model()
    ids = rand_ids(1, 10, seed=7)
    mask = torch.tensor([[True] * 6 + [False] * 4])
    other = ids.clone()
    other[0, 6:] = torch.tensor([5, 9, 13, 21])
    assert torch.allclose(model(ids, None, mask)[:, :6], model(other, None, mask)[:, :6], atol=1e-12)


def test_attention_is_bidirectional():
    model = make_model()
    ids = rand_ids(1, 8, seed=8)
    later = ids.clone()
    later[0, -1] = (ids[0, -1] + 1 - 4) % (CFG.vocab_size - 4) + 4
    assert not torch.allclose(model(ids)[0, 0], model(later)[0, 0], atol=1e-8)


def test_token_types_default_to_zero_and_matter():
    model = make_model()
    ids = rand_ids(1, 7, seed=9)
    zeros = torch.zeros_like(ids)
    assert torch.allclose(model(ids), model(ids, zeros), atol=1e-14)
    assert not torch.allclose(model(ids), model(ids, torch.ones_like(ids)), atol=1e-6)


def test_positions_start_at_zero_for_every_call():
    model = make_model()
    ids = rand_ids(1, 5, seed=10)
    full = model(torch.cat([ids, ids], 1))
    assert torch.allclose(model(ids), ref_hidden(model, ids), atol=1e-10)
    assert not torch.allclose(full[:, 5:], full[:, :5], atol=1e-6)


def test_forward_errors():
    model = make_model()
    with pytest.raises(ValueError):
        model(rand_ids(1, CFG.max_positions + 1))
    with pytest.raises(ValueError):
        model(rand_ids(2, 5), torch.zeros(2, 4, dtype=torch.long))
    with pytest.raises(ValueError):
        model(rand_ids(2, 5), None, torch.ones(2, 6, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(torch.tensor([4, 5, 6]))


def test_mlm_logits_use_the_tied_embedding():
    model = make_model()
    h = torch.randn(2, 4, CFG.d_model, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    sd = model.state_dict()
    u = h @ sd["mlm_dense.weight"].T + sd["mlm_dense.bias"]
    u = 0.5 * u * (1 + torch.erf(u / math.sqrt(2)))
    expected = ref_ln(u, sd["mlm_norm.weight"], sd["mlm_norm.bias"], CFG.ln_eps) @ sd["tok_embed.weight"].T
    assert torch.allclose(model.mlm_logits(h), expected + sd["mlm_bias"], atol=1e-10)
    model.mlm_logits(h).sum().backward()
    assert model.tok_embed.weight.grad is not None and model.mlm_bias.grad is not None


# ---------------------------------------------------------------- mask_tokens
@pytest.mark.parametrize(("seed", "p", "pm", "pr"), [(0, 0.15, 0.8, 0.1), (1, 0.3, 0.5, 0.4), (2, 0.5, 0.0, 1.0)])
def test_mask_tokens_follows_the_draw_order(seed, p, pm, pr):
    ids = rand_ids(4, 30, seed=seed)
    special = torch.zeros_like(ids, dtype=torch.bool)
    special[:, 0] = True
    got = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(seed), p, pm, pr)
    exp_in, exp_lab = ref_mask_tokens(
        ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(seed), p, pm, pr
    )
    assert torch.equal(got.inputs, exp_in) and torch.equal(got.labels, exp_lab)


@pytest.mark.parametrize(("pm", "pr"), [(1.0, 0.0), (0.8, 0.0)])
def test_mask_tokens_stops_after_two_draws_when_nothing_is_randomised(pm, pr):
    ids = rand_ids(3, 25, seed=3)
    special = torch.zeros_like(ids, dtype=torch.bool)
    g1, g2 = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
    got = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, g1, 0.4, pm, pr)
    exp_in, exp_lab = ref_mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, g2, 0.4, pm, pr)
    assert torch.equal(got.inputs, exp_in) and torch.equal(got.labels, exp_lab)
    sel = got.labels != IGNORE_INDEX
    changed = got.inputs[sel] != ids[sel]
    assert bool((got.inputs[sel][changed] == CFG.mask_id).all())
    assert torch.equal(torch.rand(5, generator=g1), torch.rand(5, generator=g2))


def test_labels_hold_original_ids_only_at_selected_positions():
    ids = rand_ids(8, 40, seed=11)
    special = torch.zeros_like(ids, dtype=torch.bool)
    special[:, [0, -1]] = True
    b = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(1), 0.5)
    sel = b.labels != IGNORE_INDEX
    assert torch.equal(b.labels[sel], ids[sel])
    assert not bool(sel[special].any())
    assert torch.equal(b.inputs[~sel], ids[~sel])
    assert b.inputs.dtype == torch.long and b.labels.dtype == torch.long


def test_selection_rate_and_80_10_10_split():
    ids = rand_ids(200, 100, seed=12)
    special = torch.zeros_like(ids, dtype=torch.bool)
    b = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(5))
    sel = b.labels != IGNORE_INDEX
    n_sel = int(sel.sum())
    assert abs(n_sel / ids.numel() - 0.15) < 0.01
    masked = int((b.inputs[sel] == CFG.mask_id).sum())
    kept = int((b.inputs[sel] == ids[sel]).sum())
    assert abs(masked / n_sel - 0.8) < 0.03
    # kept: the 10 % left alone plus random draws that hit the same id (1/V of the other 10 %)
    assert abs(kept / n_sel - (0.1 + 0.1 / CFG.vocab_size)) < 0.025


def test_mask_tokens_does_not_modify_inputs_and_is_reproducible():
    ids = rand_ids(3, 20, seed=13)
    special = torch.zeros_like(ids, dtype=torch.bool)
    before = ids.clone()
    a = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(7), 0.5)
    b = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(7), 0.5)
    c = mask_tokens(ids, special, CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(8), 0.5)
    assert torch.equal(ids, before)
    assert torch.equal(a.inputs, b.inputs) and torch.equal(a.labels, b.labels)
    assert not torch.equal(a.labels, c.labels)


def test_mask_tokens_errors():
    ids = rand_ids(2, 5)
    sp = torch.zeros_like(ids, dtype=torch.bool)
    g = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError):
        mask_tokens(ids, sp, CFG.vocab_size, CFG.mask_id, g, mlm_probability=1.5)
    with pytest.raises(ValueError):
        mask_tokens(ids, sp, CFG.vocab_size, CFG.mask_id, g, mask_replace_prob=0.8, random_replace_prob=0.3)
    with pytest.raises(ValueError):
        mask_tokens(ids, sp[:, :4], CFG.vocab_size, CFG.mask_id, g)
    with pytest.raises(ValueError):
        mask_tokens(ids[0], sp[0], CFG.vocab_size, CFG.mask_id, g)


# ---------------------------------------------------------------- mlm_loss
def test_mlm_loss_averages_over_selected_positions_only():
    logits = torch.randn(2, 5, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    labels = torch.tensor([[-100, 3, -100, -100, 6], [0, -100, -100, -100, -100]])
    terms = [
        -torch.log_softmax(logits[b, t], -1)[labels[b, t]] for b in range(2) for t in range(5) if labels[b, t] >= 0
    ]
    assert torch.allclose(mlm_loss(logits, labels), torch.stack(terms).mean(), atol=1e-12)


def test_mlm_loss_promotes_low_precision_and_keeps_graph():
    logits = torch.randn(1, 4, 9, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16).requires_grad_()
    labels = torch.tensor([[1, -100, 2, 3]])
    loss = mlm_loss(logits, labels)
    assert loss.dtype == torch.float32 and loss.dim() == 0
    loss.backward()
    assert logits.grad is not None and bool((logits.grad[0, 1] == 0).all())


def test_mlm_loss_errors():
    with pytest.raises(ValueError):
        mlm_loss(torch.zeros(1, 3, 5), torch.full((1, 3), IGNORE_INDEX))
    with pytest.raises(ValueError):
        mlm_loss(torch.zeros(3, 5), torch.zeros(3, dtype=torch.long))
    with pytest.raises(ValueError):
        mlm_loss(torch.zeros(1, 3, 5), torch.zeros(1, 4, dtype=torch.long))


def test_init_loss_is_close_to_ln_v():
    torch.manual_seed(0)
    model = Encoder(CFG)
    init_bert_weights(model)
    ids = rand_ids(8, 16, seed=3)
    b = mask_tokens(
        ids, torch.zeros_like(ids, dtype=torch.bool), CFG.vocab_size, CFG.mask_id, torch.Generator().manual_seed(0), 0.3
    )
    with torch.no_grad():
        loss = mlm_loss(model.mlm_logits(model(b.inputs)), b.labels)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.1


# ---------------------------------------------------------------- pooling
H = torch.arange(2 * 4 * 3, dtype=torch.float64).view(2, 4, 3)


def test_cls_pool_takes_position_zero():
    assert torch.equal(cls_pool(H), H[:, 0])


def test_mean_pool_ignores_padding():
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]).bool()
    expected = torch.stack([H[0, :2].mean(0), H[1].mean(0)])
    assert torch.allclose(mean_pool(H, mask), expected)
    changed = H.clone()
    changed[0, 2:] = 1e6
    assert torch.allclose(mean_pool(changed, mask), expected)


def test_last_token_pool_right_and_left_padding():
    right = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]).bool()
    left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]]).bool()
    assert torch.equal(last_token_pool(H, right), torch.stack([H[0, 2], H[1, 3]]))
    assert torch.equal(last_token_pool(H, left), torch.stack([H[0, 3], H[1, 3]]))


def test_pool_errors_and_no_mutation():
    before = H.clone()
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]]).bool()
    mean_pool(H, mask)
    last_token_pool(H, mask)
    assert torch.equal(H, before)
    with pytest.raises(ValueError):
        mean_pool(H, torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]]).bool())
    with pytest.raises(ValueError):
        last_token_pool(H, torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(ValueError):
        cls_pool(H[0])


# ---------------------------------------------------------------- building inputs
def test_build_inputs_single_and_pair():
    one = build_inputs(CFG, [7, 8])
    assert one.ids.tolist() == [[1, 7, 8, 2]] and one.token_type_ids.tolist() == [[0, 0, 0, 0]]
    assert one.attention_mask.dtype == torch.bool and bool(one.attention_mask.all())
    pair = build_inputs(CFG, [7, 8], [9, 10, 11])
    assert pair.ids.tolist() == [[1, 7, 8, 2, 9, 10, 11, 2]]
    assert pair.token_type_ids.tolist() == [[0, 0, 0, 0, 1, 1, 1, 1]]


def test_build_inputs_errors():
    with pytest.raises(ValueError):
        build_inputs(CFG, [])
    with pytest.raises(ValueError):
        build_inputs(CFG, [5], [])
    with pytest.raises(ValueError):
        build_inputs(CFG, [CFG.vocab_size])
    with pytest.raises(ValueError):
        build_inputs(CFG, list(range(4, 4 + CFG.max_positions - 1)))


def test_right_pad():
    b = right_pad([build_inputs(CFG, [7]), build_inputs(CFG, [7, 8], [9])], CFG.pad_id)
    assert b.ids.tolist() == [[1, 7, 2, 0, 0, 0], [1, 7, 8, 2, 9, 2]]
    assert b.token_type_ids.tolist() == [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1]]
    assert b.attention_mask.tolist() == [[True, True, True, False, False, False], [True] * 6]
    with pytest.raises(ValueError):
        right_pad([], CFG.pad_id)


# ---------------------------------------------------------------- bi-encoder and cross-encoder
DOCS = [[5, 6, 7, 8], [9, 10], [11, 12, 13], [5, 6, 7, 8, 14, 15], [16], [17, 18, 19]]


def test_embed_is_unit_norm_and_one_forward():
    model = make_model()
    log = ForwardLog(model)
    vectors = embed(model, DOCS)
    assert vectors.shape == (len(DOCS), CFG.d_model)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(len(DOCS), dtype=torch.float64))
    assert log.shapes == [(len(DOCS), 8)]


def test_embed_does_not_depend_on_batch_padding():
    model = make_model()
    together = embed(model, DOCS)
    for i, doc in enumerate(DOCS):
        b = build_inputs(CFG, doc)
        alone = F.normalize(model(b.ids).mean(1), dim=-1)[0]
        assert torch.allclose(together[i], alone.detach(), atol=1e-10)


def test_cross_encoder_scores_each_pair_in_one_forward():
    model = make_model()
    head = nn.Linear(CFG.d_model, 1).double()
    log = ForwardLog(model)
    queries = [[20, 21], [22, 23, 24]]
    scores = cross_encoder_scores(model, head, queries, DOCS[:3])
    assert scores.shape == (2, 3) and len(log.shapes) == 1 and log.shapes[0][0] == 6
    for qi, q in enumerate(queries):
        for di, d in enumerate(DOCS[:3]):
            b = build_inputs(CFG, q, d)
            alone = head(model(b.ids, b.token_type_ids)[:, 0]).squeeze()
            assert torch.allclose(scores[qi, di], alone.detach(), atol=1e-10)


def test_cross_encoder_is_order_sensitive():
    model = make_model()
    head = nn.Linear(CFG.d_model, 1).double()
    ab = cross_encoder_scores(model, head, [[20, 21]], [[9, 10]])
    ba = cross_encoder_scores(model, head, [[9, 10]], [[20, 21]])
    assert not torch.allclose(ab, ba, atol=1e-6)
    with pytest.raises(ValueError):
        cross_encoder_scores(model, head, [], DOCS)


def test_retrieve_then_rerank_two_forwards_and_ordering():
    model = make_model()
    head = nn.Linear(CFG.d_model, 1).double()
    vectors = embed(model, DOCS)
    log = ForwardLog(model)
    query = [5, 6, 7]
    result = retrieve_then_rerank(model, head, query, DOCS, vectors, k=3)
    assert len(log.shapes) == 2 and log.shapes[0][0] == 1 and log.shapes[1][0] == 3
    sims = vectors @ embed(model, [query])[0]
    assert result.candidates == sorted(range(len(DOCS)), key=lambda i: -sims[i].item())[:3]
    expected = cross_encoder_scores(model, head, [query], [DOCS[i] for i in result.candidates])[0]
    order = sorted(range(3), key=lambda j: -expected[j].item())
    assert result.order == [result.candidates[j] for j in order]
    assert result.cross_scores == pytest.approx([expected[j].item() for j in order], abs=1e-10)


def test_retrieve_ties_go_to_the_lower_index():
    """Ties built to be exact in IEEE arithmetic on any BLAS: a zero head gives every pair exactly the bias, and
    one-hot document vectors make every cosine one component of the query plus exact zeros."""
    model = make_model()
    head = nn.Linear(CFG.d_model, 1).double()
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(0.5)
    docs = [[9, 10], [5, 6], [9, 10], [5, 6]]
    q = embed(model, [[9, 10]])[0]
    vectors = torch.zeros(len(docs), CFG.d_model, dtype=torch.float64)
    vectors[[0, 2], int(q.argmax())] = 1.0
    vectors[[1, 3], int(q.argmin())] = 1.0
    result = retrieve_then_rerank(model, head, [9, 10], docs, vectors, k=2)
    assert result.candidates == [0, 2]
    assert result.order == [0, 2]
    assert result.cross_scores == [0.5, 0.5]


def test_retrieve_then_rerank_errors():
    model = make_model()
    head = nn.Linear(CFG.d_model, 1).double()
    vectors = embed(model, DOCS)
    with pytest.raises(ValueError):
        retrieve_then_rerank(model, head, [5], DOCS, vectors, k=0)
    with pytest.raises(ValueError):
        retrieve_then_rerank(model, head, [5], DOCS, vectors, k=len(DOCS) + 1)
    with pytest.raises(ValueError):
        retrieve_then_rerank(model, head, [5], DOCS, vectors[:3], k=2)
