"""A small BERT-style encoder: token, segment and learned position embeddings, post-LN layers with full attention
and a padding mask, the masked language modelling (MLM) head, the MLM masking procedure of Hugging Face's
DataCollatorForLanguageModeling with an explicit generator, pooling, and bi-encoder vs cross-encoder scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IGNORE_INDEX = -100  # label value that F.cross_entropy skips (its default ignore_index)


@dataclass(frozen=True)
class EncoderConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    max_positions: int  # size of the learned position table: longer inputs are rejected
    type_vocab_size: int = 2  # segment A and segment B
    ln_eps: float = 1e-12  # BERT's layer_norm_eps
    pad_id: int = 0
    cls_id: int = 1
    sep_id: int = 2
    mask_id: int = 3

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.d_ff, self.max_positions)
        if min(sizes) < 1 or self.type_vocab_size < 1:
            raise ValueError("all sizes must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be a multiple of n_heads")
        if not all(0 <= t < self.vocab_size for t in (self.pad_id, self.cls_id, self.sep_id, self.mask_id)):
            raise ValueError("special ids must be inside the vocabulary")


@dataclass(frozen=True)
class MLMBatch:
    inputs: torch.Tensor  # (batch, n) int64: ids after [MASK] / random / keep replacement
    labels: torch.Tensor  # (batch, n) int64: original id at selected positions, IGNORE_INDEX elsewhere


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor  # (batch, n) int64, right padded with pad_id
    token_type_ids: torch.Tensor  # (batch, n) int64, 0 for segment A and padding, 1 for segment B
    attention_mask: torch.Tensor  # (batch, n) bool, True at real tokens


@dataclass(frozen=True)
class Reranked:
    candidates: list[int]  # top-k document indices by bi-encoder cosine, best first
    order: list[int]  # the same indices sorted by cross-encoder score, best first
    cross_scores: list[float]  # cross-encoder score of each entry of `order`


# ------------------------------------------------------------------ provided: one post-LN encoder layer, correct
class EncoderLayer(nn.Module):
    """BERT layer: x = LN(x + attn(x)); x = LN(x + mlp(x)). Full attention; `mask` is bool (batch, 1, 1, n), True
    at keys that may be attended to (real tokens)."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)
        self.attn_norm = nn.LayerNorm(d, eps=config.ln_eps)
        self.up = nn.Linear(d, config.d_ff)
        self.down = nn.Linear(config.d_ff, d)
        self.mlp_norm = nn.LayerNorm(d, eps=config.ln_eps)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, n, d = x.shape
        heads = self.config.n_heads

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, n, heads, d // heads).transpose(1, 2)

        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = self.attn_norm(x + self.o_proj(attn.transpose(1, 2).reshape(batch, n, d)))
        return self.mlp_norm(x + self.down(F.gelu(self.up(x))))


def init_bert_weights(model: nn.Module, std: float = 0.02) -> None:
    """BERT initialisation: every Linear and Embedding weight from N(0, std^2), biases 0, LayerNorm weight 1."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.normal_(0.0, std)
            if isinstance(module, (nn.Linear, nn.LayerNorm)) and module.bias is not None:
                module.bias.zero_()
            if isinstance(module, nn.LayerNorm):
                module.weight.fill_(1.0)


# ------------------------------------------------------------------ to implement
def key_padding_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Bool (batch, 1, 1, n) from a (batch, n) mask (bool or 0/1): every query may attend to every real key, in both
    directions. ValueError if the mask is not 2-D or a row has no real token."""
    raise NotImplementedError


class Encoder(nn.Module):
    """Embeddings (token + segment + position, then LayerNorm), n_layers EncoderLayer, and the MLM head whose output
    matrix is the token embedding (weight tying) plus a bias."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.tok_embed = nn.Embedding(config.vocab_size, d)
        self.type_embed = nn.Embedding(config.type_vocab_size, d)
        self.pos_embed = nn.Embedding(config.max_positions, d)
        self.embed_norm = nn.LayerNorm(d, eps=config.ln_eps)
        self.layers = nn.ModuleList(EncoderLayer(config) for _ in range(config.n_layers))
        self.mlm_dense = nn.Linear(d, d)
        self.mlm_norm = nn.LayerNorm(d, eps=config.ln_eps)
        self.mlm_bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(
        self,
        ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hidden states (batch, n, d). Positions are 0..n-1 for every row (right padding); token_type_ids None means
        all zeros, attention_mask None means all real. ValueError on wrong shapes or n > max_positions."""
        raise NotImplementedError

    def mlm_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """(batch, n, V): LN(gelu(mlm_dense(hidden))) @ tok_embed.weight.T + mlm_bias."""
        raise NotImplementedError


def _check_probability(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def mask_tokens(
    ids: torch.Tensor,
    special_mask: torch.Tensor,
    vocab_size: int,
    mask_id: int,
    generator: torch.Generator,
    mlm_probability: float = 0.15,
    mask_replace_prob: float = 0.8,
    random_replace_prob: float = 0.1,
) -> MLMBatch:
    """The MLM corruption of DataCollatorForLanguageModeling.torch_mask_tokens (transformers 5.27.1), in its draw
    order, all draws from `generator`:
      1. selected = bernoulli(full(shape, mlm_probability) with 0 where special_mask) ;
      2. replaced = bernoulli(full(shape, mask_replace_prob)) & selected  -> mask_id ;
      3. stop here if mask_replace_prob == 1 or random_replace_prob == 0 ; otherwise
         randomised = bernoulli(full(shape, random_replace_prob / (1 - mask_replace_prob))) & selected & ~replaced ;
      4. words = randint(vocab_size, shape) ; randomised positions take words ; the rest of `selected` keep their id.
    labels = ids at selected positions, IGNORE_INDEX elsewhere. Inputs are not modified."""
    raise NotImplementedError


def mlm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over positions whose label is not IGNORE_INDEX, in float32 or wider; 0-dim tensor that
    keeps the graph. ValueError on shapes other than (B, n, V) and (B, n) or when no position is labelled."""
    raise NotImplementedError


def _check_pool_inputs(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    if hidden.dim() != 3 or attention_mask.shape != hidden.shape[:2]:
        raise ValueError("hidden must be (batch, n, d) and attention_mask (batch, n)")
    mask = attention_mask.to(torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every row needs at least one real token")
    return mask


def cls_pool(hidden: torch.Tensor) -> torch.Tensor:
    """(batch, d): the hidden state at position 0 ([CLS] when inputs are built by build_inputs)."""
    raise NotImplementedError


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """(batch, d): mean of the hidden states at real tokens only."""
    raise NotImplementedError


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """(batch, d): the hidden state at the last real token of each row, for left or right padding."""
    raise NotImplementedError


def build_inputs(config: EncoderConfig, first: Sequence[int], second: Sequence[int] | None = None) -> Batch:
    """One unpadded row: [CLS] first [SEP] with types 0, then (if given) second [SEP] with types 1. ValueError on an
    empty segment, an id outside [0, V) or a row longer than max_positions."""
    raise NotImplementedError


def right_pad(rows: Sequence[Batch], pad_id: int) -> Batch:
    """Stack single rows (from build_inputs) into one batch, right padded to the longest: ids pad_id, types 0,
    mask False. ValueError on an empty list or a row that is not a single row."""
    raise NotImplementedError


def embed(model: Encoder, texts: Sequence[Sequence[int]]) -> torch.Tensor:
    """Bi-encoder vectors (N, d): each text as [CLS] text [SEP], all in ONE right-padded forward under no_grad,
    mean_pool, then L2-normalised (F.normalize). ValueError when texts is empty."""
    raise NotImplementedError


def cross_encoder_scores(
    model: Encoder, head: nn.Linear, queries: Sequence[Sequence[int]], docs: Sequence[Sequence[int]]
) -> torch.Tensor:
    """(Q, D) scores: every pair [CLS] q [SEP] d [SEP] (types 0 then 1), rows in query-major order (q0d0, q0d1, ...),
    all in ONE right-padded forward under no_grad; score = head(hidden at [CLS]) with head: d -> 1."""
    raise NotImplementedError


def retrieve_then_rerank(
    model: Encoder,
    head: nn.Linear,
    query: Sequence[int],
    docs: Sequence[Sequence[int]],
    doc_vectors: torch.Tensor,
    k: int,
) -> Reranked:
    """Two-stage search with precomputed document vectors (from embed): one forward embeds the query, cosine
    against doc_vectors picks the top k (descending, ties to the lower index), one cross-encoder forward over the k
    pairs reorders them (descending, ties keep the bi-encoder order). ValueError when k is not in [1, len(docs)] or
    doc_vectors does not have one row per document."""
    raise NotImplementedError


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = EncoderConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_positions=32)
    model = Encoder(cfg).eval()
    init_bert_weights(model)
    ids = torch.randint(4, cfg.vocab_size, (2, 12))
    special = torch.zeros_like(ids, dtype=torch.bool)
    batch = mask_tokens(ids, special, cfg.vocab_size, cfg.mask_id, torch.Generator().manual_seed(0))
    logits = model.mlm_logits(model(batch.inputs))
    print("selected:", int((batch.labels != IGNORE_INDEX).sum()), "of", ids.numel())
    print("MLM loss at init:", mlm_loss(logits, batch.labels).item(), "ln V =", math.log(cfg.vocab_size))
    docs = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]
    print(retrieve_then_rerank(model, nn.Linear(32, 1), [5, 6], docs, embed(model, docs), k=2))
