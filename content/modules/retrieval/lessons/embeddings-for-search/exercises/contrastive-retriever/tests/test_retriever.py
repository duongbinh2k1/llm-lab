import math

import pytest
import torch
import torch.nn.functional as F
from retriever import (
    TextEncoder,
    TrainConfig,
    bm25_scores,
    build_bm25,
    dense_scores,
    grad_cache_backward,
    info_nce,
    mine_hard_negatives,
    ndcg_at_k,
    rank_documents,
    recall_at_k,
    reciprocal_rank,
    reciprocal_rank_fusion,
    sample_batch,
    symmetric_info_nce,
    synonym_corpus,
    train_retriever,
)
from torch import nn

DOCS = [[5, 6, 5, 7], [6, 8], [5, 9, 9, 9, 9, 9], [8]]


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def unit(n, d, seed=0):
    return F.normalize(torch.randn(n, d, dtype=torch.float64, generator=gen(seed)), dim=-1)


def encoder(seed=0, vocab=40, dim=12):
    torch.manual_seed(seed)
    return TextEncoder(vocab, dim).double()


def token_ids(n, length, seed=0, vocab=40):
    ids = torch.randint(1, vocab, (n, length), generator=gen(seed))
    ids[0, length // 2 :] = 0  # one padded row
    return ids


# ---------------------------------------------------------------- BM25
def ref_bm25(docs, query, k1, b):
    avg = sum(map(len, docs)) / len(docs)
    out = []
    for doc in docs:
        score = 0.0
        for t in query:
            df = sum(t in d for d in docs)
            tf = doc.count(t)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            score += idf * tf / (tf + k1 * (1 - b + b * len(doc) / avg)) if tf else 0.0
        out.append(score)
    return out


def test_bm25_index_holds_term_frequencies_and_lengths():
    index = build_bm25(DOCS)
    assert index.n_documents == 4 and tuple(index.lengths) == (4, 2, 6, 1)
    assert [tuple(p) for p in index.postings[5]] == [(0, 2), (2, 1)]
    assert [tuple(p) for p in index.postings[9]] == [(2, 5)]
    assert set(index.postings) == {5, 6, 7, 8, 9}


def test_bm25_hand_example():
    # M = 2, average length 3, term 1: df = 1, tf = 1 in a document of length 2
    scores = bm25_scores(build_bm25([[1, 2], [2, 3, 3, 4]]), [1])
    want = math.log(1 + 1.5 / 1.5) * 1 / (1 + 1.2 * (0.25 + 0.75 * 2 / 3))
    assert scores.tolist() == pytest.approx([want, 0.0])
    assert scores.dtype == torch.float64 and scores.shape == (2,)


@pytest.mark.parametrize(("k1", "b"), [(1.2, 0.75), (0.9, 0.4), (0.0, 0.5), (2.0, 0.0), (1.2, 1.0)])
def test_bm25_matches_the_formula(k1, b):
    g = gen(3)
    docs = [
        torch.randint(0, 12, (int(torch.randint(1, 15, (1,), generator=g)),), generator=g).tolist() for _ in range(25)
    ]
    index = build_bm25(docs)
    for query in ([3], [3, 7, 11], [4, 4, 1], [99, 2], []):
        assert bm25_scores(index, query, k1, b).tolist() == pytest.approx(ref_bm25(docs, query, k1, b), abs=1e-12)


def test_bm25_counts_a_repeated_query_token_and_defaults_to_lucene_parameters():
    index = build_bm25(DOCS)
    torch.testing.assert_close(bm25_scores(index, [5, 5]), 2 * bm25_scores(index, [5]))
    torch.testing.assert_close(bm25_scores(index, [5]), bm25_scores(index, [5], k1=1.2, b=0.75))


def test_bm25_scores_stay_positive_for_a_term_in_every_document():
    scores = bm25_scores(build_bm25([[1, 2], [1], [1, 3]]), [1])
    assert (scores > 0).all()


def test_bm25_errors():
    for docs in ([], [[], []]):
        with pytest.raises(ValueError):
            build_bm25(docs)
    index = build_bm25(DOCS)
    for k1, b in [(-0.1, 0.5), (1.0, -0.1), (1.0, 1.1)]:
        with pytest.raises(ValueError):
            bm25_scores(index, [5], k1, b)


def test_bm25_accepts_an_empty_document():
    scores = bm25_scores(build_bm25([[1], []]), [1])
    assert scores[0] > 0 and scores[1] == 0


def test_empty_documents_count_in_the_average_length():
    docs = [[1, 2, 2], [], [1], []]
    assert bm25_scores(build_bm25(docs), [1, 2]).tolist() == pytest.approx(ref_bm25(docs, [1, 2], 1.2, 0.75))


def test_rank_documents_breaks_ties_by_id():
    ranking = rank_documents(torch.tensor([0.0, 2.0, 0.0, 2.0, 3.0]))
    assert ranking == [4, 1, 3, 0, 2] and all(type(i) is int for i in ranking)
    assert rank_documents(torch.zeros(50)) == list(range(50))
    with pytest.raises(ValueError):
        rank_documents(torch.zeros(1, 3))


# ---------------------------------------------------------------- metrics
def test_metrics_by_hand():
    ranking, relevant = [7, 3, 9, 1, 4], {3, 4, 8}
    assert recall_at_k(ranking, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(ranking, relevant, 5) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranking, relevant, 5) == pytest.approx(1 / 2)
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    ideal = 1 + 1 / math.log2(3) + 1 / 2
    assert ndcg_at_k(ranking, dict.fromkeys(relevant, 1.0), 5) == pytest.approx(dcg / ideal)


def test_recall_divides_by_all_relevant_documents_even_beyond_k():
    assert recall_at_k([1, 2, 3], [1, 2, 3, 4], 2) == pytest.approx(0.5)


def test_reciprocal_rank_is_zero_past_the_cutoff():
    assert reciprocal_rank([5, 6, 7], [7], 2) == 0.0
    assert reciprocal_rank([5, 6, 7], [7], 3) == pytest.approx(1 / 3)


def test_ndcg_uses_graded_gains_and_an_ideal_from_all_of_them():
    gains = {0: 3.0, 1: 1.0, 2: 2.0, 3: 0.0}
    got = ndcg_at_k([1, 9, 0], gains, 2)
    assert got == pytest.approx(1.0 / (3 + 2 / math.log2(3)))
    assert ndcg_at_k([0, 2, 1, 3], gains, 4) == pytest.approx(1.0)


def test_ndcg_ideal_is_cut_at_k():
    assert ndcg_at_k([0], {0: 1.0, 1: 1.0, 2: 1.0}, 1) == pytest.approx(1.0)


def test_metric_errors():
    for metric in (recall_at_k, reciprocal_rank):
        with pytest.raises(ValueError):
            metric([1], [1], 0)
        with pytest.raises(ValueError):
            metric([1], [], 1)
    for gains, k in [({1: 1.0}, 0), ({}, 1), ({1: 0.0}, 1), ({1: 1.0, 2: -1.0}, 1)]:
        with pytest.raises(ValueError):
            ndcg_at_k([1], gains, k)


# ---------------------------------------------------------------- fusion
def test_fusion_by_hand():
    # a: 1/61 + 1/63, b: 1/62 + 1/61, c: 1/63 only, d: 1/62 only
    a, b, c, d = 10, 11, 12, 13
    assert reciprocal_rank_fusion([[a, b, c], [b, d, a]]) == [b, a, d, c]


def test_fusion_ties_go_to_the_smaller_id_and_one_ranking_is_unchanged():
    assert reciprocal_rank_fusion([[5, 2], [2, 5]]) == [2, 5]
    assert reciprocal_rank_fusion([[4, 1, 3]]) == [4, 1, 3]


def test_fusion_constant_changes_the_order():
    # one first place against two third places: 1/1 > 2/3 at k = 0, but 1/61 < 2/63 at k = 60
    rankings = [[1, 2, 9], [3, 4, 9]]
    assert reciprocal_rank_fusion(rankings, k=0)[0] == 1
    assert reciprocal_rank_fusion(rankings)[0] == 9
    # ranks start at 1: at k = 0 two second places add up to exactly one first place, so all three documents tie
    assert reciprocal_rank_fusion([[1, 9], [2, 9]], k=0) == [1, 2, 9]


def test_fusion_errors():
    for rankings, k in [([], 60), ([[1, 1]], 60), ([[1]], -1)]:
        with pytest.raises(ValueError):
            reciprocal_rank_fusion(rankings, k)


# ---------------------------------------------------------------- InfoNCE
def ref_info_nce(q, d, positives, tau):
    total = 0.0
    for i in range(len(q)):
        kept = [j for j in range(len(d)) if j == i or not positives[i, j]]
        logits = [float(q[i] @ d[j]) / tau for j in kept]
        total += math.log(sum(math.exp(v - float(q[i] @ d[i]) / tau) for v in logits))
    return total / len(q)


def test_info_nce_matches_loops_with_extra_negatives_and_other_positives():
    q, d = unit(4, 6), unit(9, 6, seed=1)
    positives = torch.zeros(4, 9, dtype=torch.bool)
    positives[range(4), range(4)] = True
    positives[0, 2] = positives[3, 7] = positives[1, 0] = True
    for tau in (0.05, 0.5):
        assert float(info_nce(q, d, positives, tau)) == pytest.approx(ref_info_nce(q, d, positives, tau), rel=1e-9)


def test_info_nce_of_identical_documents_is_log_of_the_candidate_count():
    q, d = unit(4, 6), unit(1, 6, seed=1).expand(8, 6)
    positives = torch.eye(4, 8, dtype=torch.bool)
    assert float(info_nce(q, d, positives, 0.05)) == pytest.approx(math.log(8))


def test_info_nce_gradient_pushes_with_the_softmax_probabilities():
    q, d = unit(3, 5), unit(5, 5, seed=1).requires_grad_()
    positives = torch.eye(3, 5, dtype=torch.bool)
    positives[0, 4] = True
    (grad,) = torch.autograd.grad(info_nce(q, d, positives, 0.2), d)
    logits = (q @ d.detach().T / 0.2).masked_fill(positives & ~torch.eye(3, 5, dtype=torch.bool), -torch.inf)
    residual = torch.softmax(logits, dim=1) - torch.eye(3, 5, dtype=torch.float64)
    torch.testing.assert_close(grad, residual.T @ q / 0.2 / 3)


def test_an_ignored_positive_gets_no_gradient():
    q, d = unit(2, 5), unit(3, 5, seed=1).requires_grad_()
    positives = torch.tensor([[True, False, True], [False, True, True]])
    (grad,) = torch.autograd.grad(info_nce(q, d, positives, 0.1), d)
    assert grad[2].abs().max() == 0 and grad[0].abs().max() > 0


def test_info_nce_uses_the_vectors_as_given_and_mutates_nothing():
    q, d = 2 * unit(3, 4), unit(3, 4, seed=1)
    positives = torch.eye(3, dtype=torch.bool)
    positives[0, 1] = True
    copies = [q.clone(), d.clone(), positives.clone()]
    assert float(info_nce(q, d, positives, 1.0)) == pytest.approx(ref_info_nce(q, d, positives, 1.0))
    for now, before in zip((q, d, positives), copies, strict=True):
        assert torch.equal(now, before)


def test_symmetric_loss_averages_both_directions():
    q, d = unit(4, 6), unit(8, 6, seed=1)
    positives = torch.eye(4, 8, dtype=torch.bool)
    positives[0, 3] = positives[2, 6] = True
    forward = ref_info_nce(q, d, positives, 0.1)
    backward = ref_info_nce(d[:4], q, positives[:, :4].T, 0.1)
    assert float(symmetric_info_nce(q, d, positives, 0.1)) == pytest.approx((forward + backward) / 2, rel=1e-9)


def test_info_nce_errors():
    q, d, eye = unit(3, 4), unit(3, 4, seed=1), torch.eye(3, dtype=torch.bool)
    bad = [(q, d[:2], eye[:, :2], 0.1), (q, d, eye[:2], 0.1), (q, d, eye, 0.0), (q, d, ~eye, 0.1), (q[0], d, eye, 0.1)]
    for args in bad:
        with pytest.raises(ValueError):
            info_nce(*args)


def test_info_nce_rejects_vectors_of_different_widths():
    with pytest.raises(ValueError):
        info_nce(unit(3, 4), unit(3, 5), torch.eye(3, dtype=torch.bool), 0.1)


# ---------------------------------------------------------------- hard negatives and batches
def test_hard_negatives_are_the_best_scored_irrelevant_documents():
    scores = torch.tensor([[0.9, 0.8, 0.8, 0.1, 0.7], [0.0, 0.0, 1.0, 0.0, 0.0]])
    before = scores.clone()
    assert mine_hard_negatives(scores, [{0, 4}, {2}], 2) == [[1, 2], [0, 1]]
    assert torch.equal(scores, before)


def test_hard_negative_errors():
    scores = torch.zeros(2, 3)
    for relevant, n in [([{0}], 1), ([{0}, {1}], 0), ([{0, 1}, {1}], 2)]:
        with pytest.raises(ValueError):
            mine_hard_negatives(scores, relevant, n)


def ref_batch(relevant, hard, size, g):
    rows = torch.randperm(len(relevant), generator=g)[:size].tolist()
    docs = [relevant[q][int(torch.randint(len(relevant[q]), (1,), generator=g))] for q in rows]
    if hard is not None:
        docs += [hard[q][int(torch.randint(len(hard[q]), (1,), generator=g))] for q in rows]
    return rows, docs


@pytest.mark.parametrize("with_hard", [False, True])
def test_sample_batch_follows_the_stated_draws(with_hard):
    relevant = [[i, 10 + i, 20 + i % 3] for i in range(9)]
    hard = [[(i + 1) % 9, 30, 20] for i in range(9)] if with_hard else None
    g, twin = gen(5), gen(5)
    for _ in range(4):
        batch = sample_batch(relevant, hard, 6, g)
        rows, docs = ref_batch(relevant, hard, 6, twin)
        assert batch.query_ids.tolist() == rows and batch.document_ids.tolist() == docs
        assert batch.positives.dtype == torch.bool
        assert batch.positives.tolist() == [[doc in relevant[q] for doc in docs] for q in rows]
    assert batch.positives[:, :6].diagonal().all()


def test_sample_batch_errors():
    for size in (0, 3):
        with pytest.raises(ValueError):
            sample_batch([[0], [1]], None, size, gen())


def test_a_batch_may_hold_every_query():
    batch = sample_batch([[0], [1], [2]], None, 3, gen())
    assert sorted(batch.query_ids.tolist()) == [0, 1, 2]


# ---------------------------------------------------------------- GradCache
class CountingEncoder(nn.Module):
    """Records the number of rows of each forward and whether it built a graph."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.calls = inner, []

    def forward(self, ids):
        out = self.inner(ids)
        self.calls.append((len(ids), out.requires_grad))
        return out


@pytest.mark.parametrize("chunk", [1, 3, 5, 64])
def test_grad_cache_equals_the_full_batch(chunk):
    queries, documents = token_ids(6, 5), token_ids(11, 8, seed=1)
    positives = torch.eye(6, 11, dtype=torch.bool)
    positives[1, 9] = True
    full, cached = encoder(), encoder()
    loss = info_nce(full(queries), full(documents), positives, 0.07)
    loss.backward()
    got = grad_cache_backward(cached, queries, documents, positives, 0.07, chunk)
    assert not got.requires_grad and float(got) == pytest.approx(float(loss.detach()), rel=1e-12)
    for a, b in zip(full.parameters(), cached.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-10, atol=1e-14)


def test_grad_cache_encodes_each_row_twice_in_chunks():
    model = CountingEncoder(encoder())
    grad_cache_backward(model, token_ids(5, 4), token_ids(5, 4, seed=1), torch.eye(5, dtype=torch.bool), 0.1, 2)
    assert max(rows for rows, _ in model.calls) <= 2
    assert sum(rows for rows, graph in model.calls if graph) == 10
    assert sum(rows for rows, graph in model.calls if not graph) == 10


class LiveGraphEncoder(nn.Module):
    """Tracks how many encoded rows are waiting for their backward pass."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.live, self.peak = inner, 0, 0

    def forward(self, ids):
        out, rows = self.inner(ids), len(ids)
        if out.requires_grad:
            self.live += rows
            self.peak = max(self.peak, self.live)
            out.register_hook(lambda _: self.release(rows))
        return out

    def release(self, rows):
        self.live -= rows


def test_grad_cache_frees_each_graph_before_building_the_next():
    model = LiveGraphEncoder(encoder())
    grad_cache_backward(model, token_ids(5, 4), token_ids(7, 4, seed=1), torch.eye(5, 7, dtype=torch.bool), 0.1, 2)
    assert model.live == 0 and model.peak == 2


def test_grad_cache_adds_to_existing_gradients():
    model, args = encoder(), (token_ids(4, 4), token_ids(4, 4, seed=1), torch.eye(4, dtype=torch.bool), 0.1, 2)
    grad_cache_backward(model, *args)
    once = [p.grad.clone() for p in model.parameters()]
    grad_cache_backward(model, *args)
    for p, g in zip(model.parameters(), once, strict=True):
        torch.testing.assert_close(p.grad, 2 * g)


def test_accumulating_small_batches_is_not_the_same_gradient():
    queries, documents = token_ids(8, 5), token_ids(8, 6, seed=1)
    cached, accumulated = encoder(), encoder()
    grad_cache_backward(cached, queries, documents, torch.eye(8, dtype=torch.bool), 0.1, 4)
    for s in (slice(0, 4), slice(4, 8)):
        eye = torch.eye(4, dtype=torch.bool)
        (info_nce(accumulated(queries[s]), accumulated(documents[s]), eye, 0.1) / 2).backward()
    a, b = cached.project.weight.grad, accumulated.project.weight.grad
    assert (a - b).norm() > 0.05 * a.norm()


def test_grad_cache_error():
    with pytest.raises(ValueError):
        grad_cache_backward(encoder(), token_ids(2, 3), token_ids(2, 3), torch.eye(2, dtype=torch.bool), 0.1, 0)


# ---------------------------------------------------------------- training
def test_training_follows_the_reference_loop():
    torch.set_num_threads(1)
    queries, documents = token_ids(12, 4), token_ids(20, 6, seed=1)
    relevant, hard = [[i, 12 + i % 8] for i in range(12)], [[(i + 1) % 12] for i in range(12)]
    config = TrainConfig(steps=5, batch_size=7, learning_rate=0.03, temperature=0.2)
    ours, ref = encoder(), encoder()
    losses = train_retriever(ours, queries, documents, relevant, config, gen(2), hard)
    g, opt, want = gen(2), torch.optim.AdamW(ref.parameters(), lr=0.03, weight_decay=0.0), []
    for _ in range(5):
        rows, docs = ref_batch(relevant, hard, 7, g)
        positives = torch.tensor([[doc in relevant[q] for doc in docs] for q in rows])
        loss = info_nce(ref(queries[rows]), ref(documents[docs]), positives, 0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        want.append(loss.item())
    assert losses == pytest.approx(want, rel=1e-9)
    for a, b in zip(ours.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)


def test_training_error():
    with pytest.raises(ValueError):
        train_retriever(
            encoder(), token_ids(2, 3), token_ids(2, 3), [[0], [1]], TrainConfig(steps=0, batch_size=2), gen()
        )


def test_a_trained_retriever_finds_synonyms_that_bm25_cannot():
    torch.set_num_threads(1)
    g = gen(1)
    queries, documents = synonym_corpus(600, g)
    torch.manual_seed(1)
    model = TextEncoder(vocab_size=201, dim=48)
    losses = train_retriever(model, queries[:500], documents, [[i] for i in range(500)], TrainConfig(), g)
    assert sum(losses[-10:]) < 0.3 * sum(losses[:10])
    index, scores = build_bm25(documents.tolist()), dense_scores(model, queries[500:], documents)
    dense = lexical = 0.0
    for row, target in enumerate(range(500, 600)):  # queries never trained on, ranked against every document
        dense += recall_at_k(rank_documents(scores[row]), [target], 10) / 100
        lexical += recall_at_k(rank_documents(bm25_scores(index, queries[target].tolist())), [target], 10) / 100
    assert dense > lexical + 0.15
