"""A small T5-style encoder-decoder: a bidirectional encoder, a decoder with causal self-attention and
cross-attention to the encoder output, teacher forcing, T5 span corruption with sentinel tokens, and greedy decoding
where the cross-attention keys/values are computed once per request and the self-attention cache grows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

IGNORE_INDEX = -100
KVCache = tuple[torch.Tensor, torch.Tensor]  # keys and values, each (batch, heads, n, head_dim)


@dataclass(frozen=True)
class Seq2SeqConfig:
    vocab_size: int
    d_model: int
    n_heads: int
    d_ff: int
    n_enc_layers: int
    n_dec_layers: int
    max_src_len: int  # size of the encoder position table
    max_tgt_len: int  # size of the decoder position table: decoder input positions 0..max_tgt_len-1
    pad_id: int = 0
    eos_id: int = 1
    start_id: int = 0  # decoder start token; T5 uses the pad id
    rms_eps: float = 1e-6

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.d_model, self.n_heads, self.d_ff, self.n_enc_layers, self.n_dec_layers)
        if min(sizes) < 1 or min(self.max_src_len, self.max_tgt_len) < 1:
            raise ValueError("all sizes must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be a multiple of n_heads")

    @property
    def hd(self) -> int:
        return self.d_model // self.n_heads


@dataclass(frozen=True)
class CacheSize:
    cross_bytes: int  # cross-attention K and V of every decoder layer: fixed once the encoder has run
    self_bytes: int  # self-attention K and V of every decoder layer after n_dec decoder positions


# ------------------------------------------------------------------ provided, correct
class RMSNorm(nn.Module):
    """T5 layer norm: scale by the root mean square, no mean subtraction, no bias."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Attention(nn.Module):
    """Multi-head attention projections without bias; `attend` takes already projected heads."""

    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, n, d) -> (batch, heads, n, head_dim)."""
        batch, n, _ = x.shape
        return x.view(batch, n, self.config.n_heads, self.config.hd).transpose(1, 2)

    def attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """softmax(q k^T / sqrt(head_dim) with mask) v, heads merged and o_proj applied: (batch, n_q, d)."""
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        batch, _, n_q, _ = out.shape
        return self.o_proj(out.transpose(1, 2).reshape(batch, n_q, self.config.d_model))


class MLP(nn.Module):
    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.relu(self.up(x)))


class EncoderLayer(nn.Module):
    """Pre-norm, full attention: x = x + attn(norm(x)) with key padding mask (batch, 1, 1, n_enc); x = x + mlp."""

    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_eps)
        self.attn = Attention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.rms_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.attn_norm(x)
        x = x + self.attn.attend(self.attn.split(self.attn.q_proj(h)), self.attn.split(self.attn.k_proj(h)),
                                 self.attn.split(self.attn.v_proj(h)), mask)  # fmt: skip
        return x + self.mlp(self.mlp_norm(x))


def source_mask(src_mask: torch.Tensor | None, src: torch.Tensor) -> torch.Tensor:
    """Bool (batch, 1, 1, n_enc), True at real source tokens; None means all real."""
    if src_mask is None:
        return torch.ones(src.shape[0], 1, 1, src.shape[1], dtype=torch.bool, device=src.device)
    if src_mask.shape != src.shape:
        raise ValueError("src_mask must have the shape of src")
    mask = src_mask.to(torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("every source row needs at least one real token")
    return mask[:, None, None, :]


# ------------------------------------------------------------------ to implement
class DecoderLayer(nn.Module):
    """Pre-norm decoder layer: causal self-attention, then cross-attention (queries from the decoder, keys and values
    from the encoder output), then the MLP, each with a residual connection."""

    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.self_norm = RMSNorm(config.d_model, config.rms_eps)
        self.self_attn = Attention(config)
        self.cross_norm = RMSNorm(config.d_model, config.rms_eps)
        self.cross_attn = Attention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.rms_eps)
        self.mlp = MLP(config)

    def project_memory(self, memory: torch.Tensor) -> KVCache:
        """Cross-attention keys and values (batch, heads, n_enc, head_dim) of the encoder output (batch, n_enc, d):
        cross_attn.k_proj and cross_attn.v_proj, no normalisation (the encoder already applied its final norm)."""
        return self.cross_attn.split(self.cross_attn.k_proj(memory)), self.cross_attn.split(
            self.cross_attn.v_proj(memory)
        )

    def forward(
        self,
        x: torch.Tensor,
        self_mask: torch.Tensor,
        past: KVCache | None,
        cross_kv: KVCache,
        cross_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, KVCache]:
        """x (batch, n, d) are the n newest decoder positions. Self-attention: q, k, v from self_norm(x), the new
        k, v appended after `past` along the sequence axis, mask self_mask (1 or batch, 1, n, n_past + n). Cross:
        q from cross_norm(x), keys and values `cross_kv`, mask cross_mask (batch, 1, 1, n_enc). Returns
        (x, (k, v) of the self-attention including the past)."""
        attn = self.self_attn
        h = self.self_norm(x)
        k, v = attn.split(attn.k_proj(h)), attn.split(attn.v_proj(h))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        x = x + attn.attend(attn.split(attn.q_proj(h)), k, v, self_mask)
        cross = self.cross_attn
        q = cross.split(cross.q_proj(self.cross_norm(x)))
        x = x + cross.attend(q, cross_kv[0], cross_kv[1], cross_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x, (k, v)


class Seq2Seq(nn.Module):
    """Shared token embedding for both stacks, learned positions per stack, final norms, untied lm_head."""

    def __init__(self, config: Seq2SeqConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.embed = nn.Embedding(config.vocab_size, d)
        self.src_pos = nn.Embedding(config.max_src_len, d)
        self.tgt_pos = nn.Embedding(config.max_tgt_len, d)
        self.enc_layers = nn.ModuleList(EncoderLayer(config) for _ in range(config.n_enc_layers))
        self.enc_norm = RMSNorm(d, config.rms_eps)
        self.dec_layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.n_dec_layers))
        self.dec_norm = RMSNorm(d, config.rms_eps)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Encoder output (batch, n_enc, d): embed + src_pos(0..n_enc-1), every EncoderLayer with the key padding
        mask of source_mask, then enc_norm. ValueError when n_enc > max_src_len."""
        if src.dim() != 2:
            raise ValueError("src must be (batch, n_enc)")
        n = src.shape[1]
        if n > self.config.max_src_len:
            raise ValueError("source longer than max_src_len")
        mask = source_mask(src_mask, src)
        x = self.embed(src) + self.src_pos(torch.arange(n, device=src.device))[None]
        for layer in self.enc_layers:
            x = layer(x, mask)
        return self.enc_norm(x)

    def cross_cache(self, memory: torch.Tensor) -> list[KVCache]:
        """project_memory of every decoder layer, in order: computed once per request."""
        return [cast(DecoderLayer, layer).project_memory(memory) for layer in self.dec_layers]

    def decode(
        self,
        tgt: torch.Tensor,
        cross_kvs: Sequence[KVCache],
        src_mask: torch.Tensor | None = None,
        past: Sequence[KVCache] | None = None,
    ) -> tuple[torch.Tensor, list[KVCache]]:
        """Logits (batch, n, V) for n new decoder tokens and the per-layer self-attention caches. n_past = length of
        past (0 if None); positions n_past..n_past+n-1; causal mask: new query i sees keys 0..n_past+i. Source
        padding from src_mask (shape (batch, n_enc), None = all real). ValueError when n_past + n > max_tgt_len or
        len(cross_kvs) differs from the number of decoder layers."""
        if tgt.dim() != 2:
            raise ValueError("tgt must be (batch, n)")
        if len(cross_kvs) != len(self.dec_layers) or (past is not None and len(past) != len(self.dec_layers)):
            raise ValueError("need one cache entry per decoder layer")
        n = tgt.shape[1]
        n_past = 0 if past is None else past[0][0].shape[2]
        if n_past + n > self.config.max_tgt_len:
            raise ValueError("decoder positions exceed max_tgt_len")
        n_enc = cross_kvs[0][0].shape[2]
        cross_mask = source_mask(src_mask, torch.empty(tgt.shape[0], n_enc, device=tgt.device))
        slots = torch.arange(n_past, n_past + n, device=tgt.device)
        self_mask = (torch.arange(n_past + n, device=tgt.device)[None, :] <= slots[:, None])[None, None]
        x = self.embed(tgt) + self.tgt_pos(slots)[None]
        presents: list[KVCache] = []
        for i, layer in enumerate(self.dec_layers):
            x, present = layer(x, self_mask, None if past is None else past[i], cross_kvs[i], cross_mask)
            presents.append(present)
        return self.lm_head(self.dec_norm(x)), presents

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor, src_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Teacher forcing: encode, cross_cache, one decode of the whole tgt_in without past; returns logits."""
        memory = self.encode(src, src_mask)
        logits, _ = self.decode(tgt_in, self.cross_cache(memory), src_mask)
        return logits


def shift_right(labels: torch.Tensor, start_id: int, pad_id: int) -> torch.Tensor:
    """Decoder input from labels (batch, n), as T5's _shift_right: new tensor, column 0 = start_id, column t =
    labels[:, t-1], IGNORE_INDEX replaced by pad_id. ValueError when labels is not 2-D."""
    if labels.dim() != 2:
        raise ValueError("labels must be (batch, n)")
    shifted = torch.full_like(labels, start_id)
    shifted[:, 1:] = labels[:, :-1]
    return shifted.masked_fill(shifted == IGNORE_INDEX, pad_id)


def seq2seq_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over labels != IGNORE_INDEX (no extra shift: position t predicts labels[:, t]), in float32
    or wider. ValueError on shapes other than (B, n, V), (B, n) or when nothing is labelled."""
    if logits.dim() != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits must be (B, n, V) and labels (B, n)")
    if not bool((labels != IGNORE_INDEX).any()):
        raise ValueError("no labelled position")
    dtype = torch.promote_types(logits.dtype, torch.float32)
    return F.cross_entropy(logits.to(dtype).flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX)


def _segment_lengths(num_items: int, num_segments: int, generator: torch.Generator) -> torch.Tensor:
    """Random split of num_items into num_segments non-empty runs (t5 _random_segmentation)."""
    flags = (torch.arange(num_items - 1) < num_segments - 1).long()
    flags = flags[torch.randperm(num_items - 1, generator=generator)]
    segment_id = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), flags]), dim=0)
    return torch.bincount(segment_id, minlength=num_segments)


def random_spans_noise_mask(
    length: int, generator: torch.Generator, noise_density: float = 0.15, mean_span_length: float = 3.0
) -> torch.Tensor:
    """Bool (length,) noise mask as t5's random_spans_noise_mask (no random roll):
    num_noise = round(length * noise_density) clamped to [1, length - 1] (Python round); num_spans =
    max(round(num_noise / mean_span_length), 1); noise lengths = _segment_lengths(num_noise, num_spans) drawn first,
    then non-noise lengths = _segment_lengths(length - num_noise, num_spans); spans alternate non-noise, noise, ...
    starting with non-noise. _segment_lengths(m, s): flags = (arange(m - 1) < s - 1)[randperm(m - 1)], prepend 0,
    cumsum gives the segment id of each item, bincount gives the lengths. ValueError when length < 2, the density is
    not in (0, 1) or there are fewer non-noise tokens than spans."""
    if length < 2:
        raise ValueError("length must be >= 2")
    if not 0.0 < noise_density < 1.0 or mean_span_length <= 0:
        raise ValueError("noise_density must be in (0, 1) and mean_span_length > 0")
    num_noise = min(max(round(length * noise_density), 1), length - 1)
    num_spans = max(round(num_noise / mean_span_length), 1)
    if length - num_noise < num_spans:
        raise ValueError("not enough non-noise tokens for the spans")
    noise = _segment_lengths(num_noise, num_spans, generator)
    nonnoise = _segment_lengths(length - num_noise, num_spans, generator)
    parts = []
    for keep, drop in zip(nonnoise.tolist(), noise.tolist(), strict=True):
        parts += [False] * keep + [True] * drop
    return torch.tensor(parts, dtype=torch.bool)


def _replace_runs(tokens: Sequence[int], runs: Sequence[bool], first_sentinel: int) -> list[int]:
    """Each maximal run of True becomes one sentinel: first_sentinel, first_sentinel - 1, ... in order."""
    out: list[int] = []
    sentinel = first_sentinel
    for i, (token, in_run) in enumerate(zip(tokens, runs, strict=True)):
        if not in_run:
            out.append(token)
        elif i == 0 or not runs[i - 1]:
            out.append(sentinel)
            sentinel -= 1
    return out


def span_corruption(
    tokens: Sequence[int], noise_mask: Sequence[bool] | torch.Tensor, first_sentinel: int, eos_id: int
) -> tuple[list[int], list[int]]:
    """T5 span corruption (t5 noise_span_to_unique_sentinel applied to inputs with the mask and to targets with its
    complement, then EOS on both). inputs: every run of noise tokens -> one sentinel; targets: every run of non-noise
    tokens -> one sentinel; the k-th run gets first_sentinel - k (T5: <extra_id_0> = last vocabulary id, counting
    down). ValueError when lengths differ or tokens is empty."""
    mask = [bool(m) for m in (noise_mask.tolist() if isinstance(noise_mask, torch.Tensor) else noise_mask)]
    if len(tokens) == 0 or len(mask) != len(tokens):
        raise ValueError("tokens and noise_mask must be non-empty and of equal length")
    inputs = _replace_runs(tokens, mask, first_sentinel) + [eos_id]
    targets = _replace_runs(tokens, [not m for m in mask], first_sentinel) + [eos_id]
    return inputs, targets


def greedy_decode(
    model: Seq2Seq, src: torch.Tensor, src_mask: torch.Tensor | None, max_new_tokens: int
) -> list[list[int]]:
    """Greedy generation under torch.inference_mode, mode restored. Encode once; cross_cache once; first decoder
    input is start_id for every row; each step: argmax of the last logits (ties to the lowest id), finished rows
    get pad_id, a row finishes after emitting eos_id (kept in its output); stop when all rows finished or after
    max_new_tokens tokens, without a forward after the last token; otherwise decode exactly the new token of every
    row with the growing self-attention cache. ValueError when max_new_tokens < 1 or > max_tgt_len."""
    cfg = model.config
    if not 1 <= max_new_tokens <= cfg.max_tgt_len:
        raise ValueError("max_new_tokens must be in [1, max_tgt_len]")
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            memory = model.encode(src, src_mask)
            cross = model.cross_cache(memory)
            batch = src.shape[0]
            token = torch.full((batch, 1), cfg.start_id, dtype=torch.long, device=src.device)
            logits, past = model.decode(token, cross, src_mask)
            outputs: list[list[int]] = [[] for _ in range(batch)]
            done = [False] * batch
            for step in range(max_new_tokens):
                chosen = logits[:, -1].argmax(dim=-1)
                for row in range(batch):
                    if done[row]:
                        chosen[row] = cfg.pad_id
                        continue
                    outputs[row].append(int(chosen[row]))
                    done[row] = int(chosen[row]) == cfg.eos_id
                if all(done) or step == max_new_tokens - 1:
                    break
                logits, past = model.decode(chosen[:, None], cross, src_mask, past)
    finally:
        model.train(was_training)
    return outputs


def cache_bytes(config: Seq2SeqConfig, n_enc: int, n_dec: int, bytes_per_value: int, batch: int = 1) -> CacheSize:
    """Bytes of the decoder caches for `batch` requests: cross = 2 * n_dec_layers * n_enc * d_model values per
    request, self = 2 * n_dec_layers * n_dec * d_model (multi-head attention: heads * head_dim = d_model)."""
    if min(n_enc, n_dec, bytes_per_value, batch) < 0:
        raise ValueError("sizes must be >= 0")
    per_position = 2 * config.n_dec_layers * config.d_model * bytes_per_value * batch
    return CacheSize(cross_bytes=per_position * n_enc, self_bytes=per_position * n_dec)


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = Seq2SeqConfig(vocab_size=50, d_model=32, n_heads=4, d_ff=64, n_enc_layers=2, n_dec_layers=2,
                        max_src_len=32, max_tgt_len=16)  # fmt: skip
    model = Seq2Seq(cfg)
    tokens = list(range(10, 30))
    mask = random_spans_noise_mask(len(tokens), torch.Generator().manual_seed(0))
    inputs, targets = span_corruption(tokens, mask, first_sentinel=cfg.vocab_size - 1, eos_id=cfg.eos_id)
    print("inputs: ", inputs)
    print("targets:", targets)
    labels = torch.tensor([targets])
    loss = seq2seq_loss(model(torch.tensor([inputs]), shift_right(labels, cfg.start_id, cfg.pad_id)), labels)
    print("loss at init:", loss.item(), "ln V =", math.log(cfg.vocab_size))
    print("greedy:", greedy_decode(model, torch.tensor([inputs]), None, 8))
    tiny = Seq2SeqConfig(vocab_size=51865, d_model=384, n_heads=6, d_ff=1536, n_enc_layers=4, n_dec_layers=4,
                         max_src_len=1500, max_tgt_len=448)  # fmt: skip
    print("Whisper tiny shaped caches, FP16, 1500 encoder and 448 decoder positions:", cache_bytes(tiny, 1500, 448, 2))
