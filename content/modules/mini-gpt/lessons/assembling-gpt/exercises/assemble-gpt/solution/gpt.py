"""A small Llama-style GPT around the decoder block of section 8.2: token embedding, n_layers pre-norm blocks, a final
RMSNorm and an LM head tied to the embedding; GPT-2 style initialisation; the shifted next-token loss with padding;
and batched generation with left padding, an attention mask, position ids and a KV cache."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IGNORE_INDEX = -100  # label value that F.cross_entropy skips (its default ignore_index)
KVCache = tuple[torch.Tensor, torch.Tensor]  # keys and values of one layer, each (batch, kv_heads, n, head_dim)
RESIDUAL_OUTPUTS = ("o_proj.weight", "down_proj.weight")  # the two projections that write into the residual stream
TokenChooser = Callable[[torch.Tensor], torch.Tensor]  # logits (batch, vocab) -> token ids (batch,)


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    max_seq_len: int  # context window: cached plus new positions may not exceed it
    rms_eps: float = 1e-5
    rope_base: float = 10000.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        sizes = (self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.n_kv_heads, self.d_ff)
        if min(sizes) < 1 or self.max_seq_len < 1:
            raise ValueError("all sizes must be >= 1")
        if self.d_model % self.n_heads != 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("d_model must be a multiple of n_heads, and n_heads a multiple of n_kv_heads")
        if self.hd % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

    @property
    def hd(self) -> int:
        return self.d_model // self.n_heads


# ------------------------------------------------------------------ provided: the block of section 8.2, correct
class RMSNorm(nn.Module):
    """Hugging Face LlamaRMSNorm: normalise in float32 (or wider), cast back, then multiply by the weight."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.to(torch.promote_types(x.dtype, torch.float32))
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of shape (batch, 1, n, head_dim) for integer positions (batch, n), split-halves layout, float64."""
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = positions.to(torch.float64)[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)[:, None]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x (batch, heads, n, head_dim) by position (section 8.1, lesson 2)."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos.to(x.dtype) + rotated * sin.to(x.dtype)).to(x.dtype)


class Attention(nn.Module):
    """Causal GQA with a KV cache. `mask` is boolean (batch, 1, n_q, n_k), True where attention is allowed."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        hd = config.hd
        self.q_proj = nn.Linear(config.d_model, config.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(config.n_heads * hd, config.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor, past: KVCache | None
    ) -> tuple[torch.Tensor, KVCache]:
        cfg = self.config
        batch, n_new, _ = x.shape
        q = self.q_proj(x).view(batch, n_new, cfg.n_heads, cfg.hd).transpose(1, 2)
        k = self.k_proj(x).view(batch, n_new, cfg.n_kv_heads, cfg.hd).transpose(1, 2)
        v = self.v_proj(x).view(batch, n_new, cfg.n_kv_heads, cfg.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        group = cfg.n_heads // cfg.n_kv_heads
        out = F.scaled_dot_product_attention(
            q, k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1), attn_mask=mask
        )
        out = out.transpose(1, 2).reshape(batch, n_new, cfg.n_heads * cfg.hd)
        return self.o_proj(out), (k, v)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Pre-norm decoder block: x = x + attn(attn_norm(x)); x = x + mlp(mlp_norm(x))."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.rms_eps)
        self.attn = Attention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.rms_eps)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor, past: KVCache | None
    ) -> tuple[torch.Tensor, KVCache]:
        attn_out, present = self.attn(self.attn_norm(x), cos, sin, mask, past)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, present


# ------------------------------------------------------------------ to implement
def position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Positions (batch, n) int64 from a boolean mask (batch, n): the running count of real tokens minus one, so the
    first real token of every row is at position 0; padded slots get 0 (as Hugging Face generate does).
    """
    mask = attention_mask.to(torch.bool)
    return (mask.long().cumsum(-1) - 1).masked_fill(~mask, 0)


def make_attention_mask(attention_mask: torch.Tensor, n_q: int) -> torch.Tensor:
    """Boolean (batch, 1, n_q, n_k) mask for n_q new queries that are the LAST n_q of the n_k positions described by
    attention_mask (batch, n_k). Query i (absolute slot i + n_k - n_q) may see key j iff j <= its slot AND
    (key j is a real token OR j is the query's own slot), so a padded query sees at least itself.
    """
    mask = attention_mask.to(torch.bool)
    n_k = mask.shape[1]
    if not 1 <= n_q <= n_k:
        raise ValueError("need 1 <= n_q <= n_k")
    slots = torch.arange(n_k - n_q, n_k)[:, None]
    keys = torch.arange(n_k)[None, :]
    causal = keys <= slots
    allowed = causal & (mask[:, None, :] | (keys == slots))
    return allowed[:, None]


class GPT(nn.Module):
    """embed -> n_layers Block -> norm (final RMSNorm) -> lm_head, no biases anywhere; lm_head.weight IS
    embed.weight when config.tie_embeddings.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.d_model, config.rms_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed.weight

    def forward(
        self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None, past: list[KVCache] | None = None
    ) -> tuple[torch.Tensor, list[KVCache]]:
        """Logits (batch, n, vocab) for ids (batch, n) that follow the cached positions, and the new cache.
        attention_mask (batch, n_past + n) covers cached and new slots (None = all real). Positions come from
        position_ids(attention_mask), last n columns. ValueError on a mask of the wrong shape or when n_past + n
        exceeds max_seq_len.
        """
        cfg = self.config
        batch, n_new = ids.shape
        n_past = 0 if past is None else past[0][0].shape[2]
        if n_past + n_new > cfg.max_seq_len:
            raise ValueError(f"{n_past + n_new} positions exceed max_seq_len {cfg.max_seq_len}")
        if attention_mask is None:
            attention_mask = torch.ones(batch, n_past + n_new, dtype=torch.bool)
        if tuple(attention_mask.shape) != (batch, n_past + n_new):
            raise ValueError(f"attention_mask must have shape {(batch, n_past + n_new)}")
        cos, sin = rope_cos_sin(position_ids(attention_mask)[:, n_past:], cfg.hd, cfg.rope_base)
        mask = make_attention_mask(attention_mask, n_new)
        x = self.embed(ids)
        presents: list[KVCache] = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, cos, sin, mask, None if past is None else past[i])
            presents.append(present)
        return self.lm_head(self.norm(x)), presents


def init_weights(model: GPT, std: float = 0.02) -> None:
    """In place, under torch.no_grad, in the order of model.named_parameters() (a tied weight appears once): names
    ending in "norm.weight" = 1; names ending in "o_proj.weight" or "down_proj.weight" ~ N(0, std / sqrt(2 L));
    every other parameter (the embedding included) ~ N(0, std).
    """
    residual_std = std / math.sqrt(2 * model.config.n_layers)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            elif name.endswith(RESIDUAL_OUTPUTS):
                p.normal_(0.0, residual_std)
            else:
                p.normal_(0.0, std)


def count_parameters(config: GPTConfig) -> int:
    """Parameters of GPT(config) from the config alone."""
    d, hd = config.d_model, config.hd
    attention = 2 * d * config.n_heads * hd + 2 * d * config.n_kv_heads * hd
    layer = attention + 3 * d * config.d_ff + 2 * d
    embeddings = config.vocab_size * d * (1 if config.tie_embeddings else 2)
    return config.n_layers * layer + embeddings + d


def shift_labels(
    ids: torch.Tensor, attention_mask: torch.Tensor | None = None, ignore_index: int = IGNORE_INDEX
) -> torch.Tensor:
    """Labels (batch, n) int64 aligned with the logits: labels[:, t] = ids[:, t + 1] when slots t and t + 1 are both
    real tokens, else ignore_index; the last column is always ignore_index. A new tensor; inputs are not modified.
    """
    if ids.ndim != 2:
        raise ValueError("ids must be (batch, n)")
    mask = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.to(torch.bool)
    if mask.shape != ids.shape:
        raise ValueError("attention_mask must have the shape of ids")
    labels = torch.full_like(ids, ignore_index, dtype=torch.long)
    keep = mask[:, :-1] & mask[:, 1:]
    labels[:, :-1] = torch.where(keep, ids[:, 1:].long(), torch.full_like(labels[:, :-1], ignore_index))
    return labels


def lm_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """Mean cross-entropy over the positions whose label is not ignore_index, computed in at least float32; a 0-d
    tensor that keeps the graph. ValueError on shapes other than (B, n, V) and (B, n), or when no label counts.
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits must be (B, n, V) and labels (B, n)")
    if not bool((labels != ignore_index).any()):
        raise ValueError("no position has a label")
    wide = logits.to(torch.promote_types(logits.dtype, torch.float32))
    return F.cross_entropy(wide.flatten(0, 1), labels.flatten(), ignore_index=ignore_index)


def left_pad(prompts: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, attention_mask), both (batch, longest prompt): each prompt right-aligned, pad_id in front, mask True on
    the real tokens. ValueError on no prompt or an empty prompt.
    """
    if len(prompts) == 0 or any(len(p) == 0 for p in prompts):
        raise ValueError("need at least one prompt and no empty prompt")
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros(len(prompts), width, dtype=torch.bool)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt) :] = torch.tensor(list(prompt), dtype=torch.long)
        mask[row, width - len(prompt) :] = True
    return ids, mask


def greedy(logits: torch.Tensor) -> torch.Tensor:
    """The highest-logit token of each row (batch, vocab) -> (batch,); ties go to the lowest id."""
    return logits.argmax(dim=-1)


def sample(logits: torch.Tensor, generator: torch.Generator, temperature: float = 1.0) -> torch.Tensor:
    """One token per row drawn from softmax(logits / temperature) in float64 with torch.multinomial and generator."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    probs = torch.softmax(logits.to(torch.float64) / temperature, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def generate(
    model: GPT,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    choose: TokenChooser = greedy,
    eos_id: int | None = None,
    pad_id: int = 0,
) -> list[list[int]]:
    """Generate up to max_new_tokens per prompt in one left-padded batch: one prefill forward over the whole padded
    batch, then one forward per new token with the KV cache, never a forward after the last token. Each step:
    choose(logits of the last slot) for every row; rows already finished get pad_id; the new slot's mask is True for
    every row. A row finishes after emitting eos_id (kept in its output). Stops when every row is finished or after
    max_new_tokens. Runs in eval mode under torch.inference_mode and restores the model's mode. ValueError when
    max_new_tokens < 1, a token or pad_id is outside [0, vocab), or the padded prompt length plus max_new_tokens exceeds
    max_seq_len.
    """
    cfg = model.config
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if not 0 <= pad_id < cfg.vocab_size:
        raise ValueError("pad_id outside the vocabulary")
    ids, mask = left_pad(prompts, pad_id)
    if int(ids.min()) < 0 or int(ids.max()) >= cfg.vocab_size:
        raise ValueError("token id outside the vocabulary")
    if ids.shape[1] + max_new_tokens > cfg.max_seq_len:
        raise ValueError("prompt plus max_new_tokens exceeds the context window")
    outputs: list[list[int]] = [[] for _ in prompts]
    done = torch.zeros(len(prompts), dtype=torch.bool)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            logits, past = model(ids, attention_mask=mask)
            for step in range(max_new_tokens):
                chosen = choose(logits[:, -1, :])
                chosen = torch.where(done, torch.full_like(chosen, pad_id), chosen)
                for row, token in enumerate(chosen.tolist()):
                    if not done[row]:
                        outputs[row].append(token)
                        done[row] = eos_id is not None and token == eos_id
                if bool(done.all()) or step == max_new_tokens - 1:
                    break
                mask = torch.cat([mask, torch.ones(len(prompts), 1, dtype=torch.bool)], dim=1)
                logits, past = model(chosen[:, None], attention_mask=mask, past=past)
    finally:
        model.train(was_training)
    return outputs


if __name__ == "__main__":
    config = GPTConfig(vocab_size=257, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=172, max_seq_len=64)
    torch.manual_seed(0)
    model = GPT(config)
    init_weights(model)
    print(f"parameters: {count_parameters(config):,} (model: {sum(p.numel() for p in model.parameters()):,})")
    ids = torch.randint(0, 256, (4, 32))
    loss = lm_loss(model(ids)[0], shift_labels(ids))
    print(f"loss at init {loss.item():.4f}, ln V = {math.log(config.vocab_size):.4f}")
    prompts = [list(b"Hello"), list(b"GPT")]
    print("greedy:", generate(model, prompts, max_new_tokens=8, pad_id=256))
