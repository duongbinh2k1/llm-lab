"""Search over a small corpus: BM25, a bi-encoder trained with InfoNCE, ranking metrics and rank fusion.

A document is known by its row number in the corpus. A ranking is a list of document ids, best first.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

PAD_ID = 0
RRF_K = 60


# ------------------------------------------------------------------------------------------------ provided
@dataclass(frozen=True)
class BM25Index:
    """Inverted index. `postings[t]` lists (document id, term frequency) by increasing id."""

    postings: Mapping[int, tuple[tuple[int, int], ...]]
    lengths: tuple[int, ...]

    @property
    def n_documents(self) -> int:
        return len(self.lengths)


@dataclass(frozen=True)
class Batch:
    """B queries and C >= B documents. Document row i is the target of query row i; `positives` is bool (B, C)."""

    query_ids: Tensor
    document_ids: Tensor
    positives: Tensor


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 200
    batch_size: int = 32
    learning_rate: float = 1e-2
    temperature: float = 0.05


class TextEncoder(nn.Module):
    """Mean of the token embeddings over non-padding tokens, a linear map, then unit length: (B, n) -> (B, d)."""

    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
        self.project = nn.Linear(dim, dim, bias=False)

    def forward(self, ids: Tensor) -> Tensor:
        mask = (ids != PAD_ID).unsqueeze(-1).to(self.embed.weight.dtype)
        total = (self.embed(ids) * mask).sum(dim=1)
        return F.normalize(self.project(total / mask.sum(dim=1).clamp_min(1.0)), dim=-1)


@torch.no_grad()
def dense_scores(encoder: nn.Module, queries: Tensor, documents: Tensor) -> Tensor:
    """Dot products of the encoded queries and documents, (Q, M)."""
    scores: Tensor = encoder(queries) @ encoder(documents).T
    return scores


def synonym_corpus(n_documents: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Documents of 8 distinct concepts out of 100, and one query per document with 4 of its concepts.

    Concept c is written as token 1 + c in a document and as token 101 + c in a query, except that each query token
    keeps the document's spelling with probability 0.2: a lexical match sees little of the relation.
    """
    order = torch.rand((n_documents, 100), generator=generator).argsort(dim=1)
    documents = 1 + order[:, :8]
    keep = torch.rand((n_documents, 4), generator=generator) < 0.2
    return torch.where(keep, documents[:, :4], documents[:, :4] + 100), documents


def _check_cutoff(k: int) -> None:
    if k < 1:
        raise ValueError("k must be positive")


# ------------------------------------------------------------------------------------------------ BM25
def build_bm25(documents: Sequence[Sequence[int]]) -> BM25Index:
    """Index documents given as token id lists. ValueError when there is no document or no token at all."""
    postings: dict[int, list[tuple[int, int]]] = {}
    for doc_id, tokens in enumerate(documents):
        for token, frequency in Counter(tokens).items():
            postings.setdefault(token, []).append((doc_id, frequency))
    if not postings:
        raise ValueError("the corpus has no tokens")
    return BM25Index({t: tuple(p) for t, p in postings.items()}, tuple(len(d) for d in documents))


def bm25_scores(index: BM25Index, query: Sequence[int], k1: float = 1.2, b: float = 0.75) -> Tensor:
    """Lucene's BM25 with exact lengths, float64 (M,). A token repeated in the query counts each time.

    score(q, c) = sum_{t in q} ln(1 + (M - df + 0.5) / (df + 0.5)) * tf / (tf + k1 * (1 - b + b * |c| / avg length)).
    ValueError unless k1 >= 0 and 0 <= b <= 1.
    """
    if k1 < 0 or not 0 <= b <= 1:
        raise ValueError("need k1 >= 0 and 0 <= b <= 1")
    average = sum(index.lengths) / index.n_documents
    scores = [0.0] * index.n_documents
    for token in query:
        posting = index.postings.get(token, ())
        idf = math.log(1 + (index.n_documents - len(posting) + 0.5) / (len(posting) + 0.5))
        for doc_id, tf in posting:
            saturation = k1 * (1 - b + b * index.lengths[doc_id] / average)
            scores[doc_id] += idf * tf / (tf + saturation)
    return torch.tensor(scores, dtype=torch.float64)


def rank_documents(scores: Tensor) -> list[int]:
    """All document ids by decreasing score, equal scores by smaller id. ValueError unless `scores` is 1-D."""
    if scores.ndim != 1:
        raise ValueError("scores must be 1-D")
    return [int(i) for i in torch.sort(scores, descending=True, stable=True).indices]


# ------------------------------------------------------------------------------------------------ metrics and fusion
def recall_at_k(ranking: Sequence[int], relevant: Collection[int], k: int) -> float:
    """|top k ∩ relevant| / |relevant|. ValueError when k < 1 or `relevant` is empty."""
    _check_cutoff(k)
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    return len(set(ranking[:k]) & set(relevant)) / len(set(relevant))


def reciprocal_rank(ranking: Sequence[int], relevant: Collection[int], k: int) -> float:
    """1 / rank of the first relevant document within the top k (ranks start at 1), else 0. Same ValueErrors."""
    _check_cutoff(k)
    if not relevant:
        raise ValueError("a query needs at least one relevant document")
    return next((1 / rank for rank, doc in enumerate(ranking[:k], start=1) if doc in relevant), 0.0)


def ndcg_at_k(ranking: Sequence[int], gains: Mapping[int, float], k: int) -> float:
    """DCG@k / ideal DCG@k with DCG = sum of gain / log2(rank + 1); documents missing from `gains` have gain 0.

    The ideal ranking sorts all of `gains` in decreasing order. ValueError when k < 1, a gain is negative or none is
    positive.
    """
    _check_cutoff(k)
    if min(gains.values(), default=0.0) < 0 or max(gains.values(), default=0.0) <= 0:
        raise ValueError("gains must be non-negative with at least one positive")

    def dcg(values: Sequence[float]) -> float:
        return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(values, start=1))

    ideal = sorted(gains.values(), reverse=True)[:k]
    return dcg([gains.get(doc, 0.0) for doc in ranking[:k]]) / dcg(ideal)


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Order every document of any ranking by sum of 1 / (k + rank), ranks from 1, equal computed sums (added in the
    order of `rankings`) by smaller id.

    A document missing from a ranking gets nothing from it. ValueError when there is no ranking, k < 0 or a ranking
    repeats a document.
    """
    if not rankings or k < 0:
        raise ValueError("need at least one ranking and k >= 0")
    scores: dict[int, float] = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("a ranking repeats a document")
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc))


# ------------------------------------------------------------------------------------------------ contrastive training
def info_nce(queries: Tensor, documents: Tensor, positives: Tensor, temperature: float) -> Tensor:
    """Mean over rows i of -log softmax(queries[i] . documents / temperature)[i].

    `positives` is bool (B, C), C >= B, True where a document is relevant to a query. Row i's target is document i;
    every other positive of row i is removed from its softmax, being neither target nor negative. Vectors are used as
    given. ValueError on a shape mismatch (vectors of different widths included), a temperature <= 0 or a
    False on the diagonal of `positives`.
    """
    batch_size = len(queries)
    if (
        queries.ndim != 2
        or documents.ndim != 2
        or positives.shape != (batch_size, len(documents))
        or len(documents) < batch_size
    ):
        raise ValueError("expected (B, d), (C, d) and (B, C) with C >= B")
    if queries.shape[1] != documents.shape[1]:
        raise ValueError("queries and documents must have the same width")
    if temperature <= 0 or not bool(positives.diagonal().all()):
        raise ValueError("temperature must be positive and document i relevant to query i")
    ignored = positives.clone()
    ignored.fill_diagonal_(False)
    logits = (queries @ documents.T / temperature).masked_fill(ignored, float("-inf"))
    return F.cross_entropy(logits, torch.arange(batch_size, device=logits.device))


def symmetric_info_nce(queries: Tensor, documents: Tensor, positives: Tensor, temperature: float) -> Tensor:
    """Average of query -> document InfoNCE over all C documents and document -> query InfoNCE over the B targets."""
    batch_size = len(queries)
    forward = info_nce(queries, documents, positives, temperature)
    backward = info_nce(documents[:batch_size], queries, positives[:, :batch_size].T, temperature)
    return (forward + backward) / 2


def mine_hard_negatives(scores: Tensor, relevant: Sequence[Collection[int]], n: int) -> list[list[int]]:
    """For each query (row of `scores`), the n best-scored documents that are not relevant, best first, ties by id.

    ValueError when n < 1, the number of rows differs, or a query has fewer than n documents that are not relevant.
    """
    if n < 1 or scores.ndim != 2 or len(scores) != len(relevant):
        raise ValueError("need n >= 1 and one row of scores per query")
    mined = [
        [doc for doc in rank_documents(row) if doc not in rel][:n] for row, rel in zip(scores, relevant, strict=True)
    ]
    if any(len(row) < n for row in mined):
        raise ValueError("a query has fewer than n negatives")
    return mined


def sample_batch(
    relevant: Sequence[Sequence[int]],
    hard_negatives: Sequence[Sequence[int]] | None,
    batch_size: int,
    generator: torch.Generator,
) -> Batch:
    """Draw a batch. Order of draws, all from `generator`:

    1. query ids: the first `batch_size` of torch.randperm(number of queries);
    2. for each of them in order, its target: relevant[q][torch.randint(len(relevant[q]), (1,))];
    3. with `hard_negatives`, for each query in order, one more document drawn the same way from hard_negatives[q].
    The C = B or 2B documents are the targets then the hard negatives, repeats included. `positives[i, j]` is whether
    document j is in relevant[query i]. ValueError unless 1 <= batch_size <= number of queries.
    """
    if not 1 <= batch_size <= len(relevant):
        raise ValueError("batch_size must be in [1, number of queries]")

    def draw(options: Sequence[int]) -> int:
        return options[int(torch.randint(len(options), (1,), generator=generator))]

    query_ids = torch.randperm(len(relevant), generator=generator)[:batch_size]
    rows = [int(q) for q in query_ids]
    documents = [draw(relevant[q]) for q in rows]
    if hard_negatives is not None:
        documents += [draw(hard_negatives[q]) for q in rows]
    positives = torch.tensor([[doc in relevant[q] for doc in documents] for q in rows])
    return Batch(query_ids, torch.tensor(documents), positives)


def grad_cache_backward(
    encoder: nn.Module, queries: Tensor, documents: Tensor, positives: Tensor, temperature: float, chunk_size: int
) -> Tensor:
    """Add the gradient of info_nce over the whole batch to the encoder, holding one chunk's graph at a time.

    `queries` and `documents` are padded id matrices. (1) Encode both in chunks of `chunk_size` rows without a graph.
    (2) Compute the loss on those vectors and its gradient with respect to them. (3) Encode each chunk again with a
    graph and backpropagate the stored gradient of its rows. Returns the detached loss. The encoder must be
    deterministic (no dropout). ValueError when chunk_size < 1.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    chunks = [*queries.split(chunk_size), *documents.split(chunk_size)]
    with torch.no_grad():
        vectors = torch.cat([encoder(chunk) for chunk in chunks])
    vectors.requires_grad_()
    loss = info_nce(vectors[: len(queries)], vectors[len(queries) :], positives, temperature)
    (cache,) = torch.autograd.grad(loss, vectors)
    start = 0
    for chunk in chunks:
        encoder(chunk).backward(cache[start : start + len(chunk)])
        start += len(chunk)
    return loss.detach()


def train_retriever(
    encoder: nn.Module,
    queries: Tensor,
    documents: Tensor,
    relevant: Sequence[Sequence[int]],
    config: TrainConfig,
    generator: torch.Generator,
    hard_negatives: Sequence[Sequence[int]] | None = None,
) -> list[float]:
    """Train in place with torch.optim.AdamW(lr=config.learning_rate, weight_decay=0); the loss before each update.

    Each step: sample_batch, encode its queries and documents, info_nce, zero_grad, backward, step.
    ValueError unless config.steps >= 1.
    """
    if config.steps < 1:
        raise ValueError("steps must be positive")
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=config.learning_rate, weight_decay=0.0)
    losses = []
    for _ in range(config.steps):
        batch = sample_batch(relevant, hard_negatives, config.batch_size, generator)
        loss = info_nce(
            encoder(queries[batch.query_ids]),
            encoder(documents[batch.document_ids]),
            batch.positives,
            config.temperature,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


if __name__ == "__main__":
    rng = torch.Generator().manual_seed(0)
    query_tokens, document_tokens = synonym_corpus(600, rng)
    torch.manual_seed(0)
    model = TextEncoder(vocab_size=201, dim=48)
    history = train_retriever(model, query_tokens[:400], document_tokens, [[i] for i in range(400)], TrainConfig(), rng)
    bm25 = build_bm25(document_tokens.tolist())
    dense = dense_scores(model, query_tokens[400:], document_tokens)
    print(f"loss {history[0]:.2f} -> {history[-1]:.2f}; recall@10 on the 200 queries never trained on:")
    totals = {"BM25": 0.0, "dense": 0.0, "fused": 0.0}
    for row, target in enumerate(range(400, 600)):
        lexical = rank_documents(bm25_scores(bm25, query_tokens[target].tolist()))
        semantic = rank_documents(dense[row])
        fused = reciprocal_rank_fusion([lexical, semantic])
        for name, result in (("BM25", lexical), ("dense", semantic), ("fused", fused)):
            totals[name] += recall_at_k(result, [target], 10) / 200
    print("  ".join(f"{name} {value:.3f}" for name, value in totals.items()))
