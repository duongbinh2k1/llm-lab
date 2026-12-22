"""Training pieces for a small GPT on a token stream: random contiguous windows, AdamW parameter groups with and
without weight decay, linear warmup then cosine decay to a floor, a clipped training step, an overfit-one-batch check,
the training loop, and a sliding-window evaluation in bits per token that scores every token exactly once."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

BETAS = (0.9, 0.95)  # AdamW betas of GPT-3 and Llama
ADAM_EPS = 1e-8


@dataclass(frozen=True)
class StepStats:
    loss: float  # mean cross-entropy of the batch, nats per token, before the update
    grad_norm: float  # global gradient norm before clipping


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch_size: int
    context: int
    peak_lr: float
    warmup_steps: int
    min_lr: float
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class TrainLog:
    losses: list[float]
    lrs: list[float]
    grad_norms: list[float]


@dataclass(frozen=True)
class EvalResult:
    bits_per_token: float
    n_scored: int


def as_token_stream(tokens: object) -> torch.Tensor:
    """A 1-D int64 copy of tokens; ValueError if it is not a 1-D integer sequence or tensor."""
    t = torch.as_tensor(tokens).clone()
    if t.ndim != 1 or t.dtype.is_floating_point or t.dtype == torch.bool:
        raise ValueError("tokens must be a 1-D integer sequence")
    return t.long()


def sample_windows(
    tokens: torch.Tensor, batch_size: int, context: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """(x, y), each (batch_size, context) int64: starts = ONE call torch.randint(0, len(tokens) - context,
    (batch_size,), generator=generator); x[i] = tokens[s : s + context], y[i] = tokens[s + 1 : s + context + 1].
    ValueError when batch_size < 1, context < 1, or len(tokens) < context + 1.
    """
    stream = as_token_stream(tokens)
    if batch_size < 1 or context < 1:
        raise ValueError("batch_size and context must be >= 1")
    if len(stream) < context + 1:
        raise ValueError("stream shorter than context + 1")
    starts = torch.randint(0, len(stream) - context, (batch_size,), generator=generator)
    offsets = starts[:, None] + torch.arange(context + 1)[None, :]
    windows = stream[offsets]
    return windows[:, :-1].clone(), windows[:, 1:].clone()


def decay_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    """Two AdamW groups in model.named_parameters() order (a tied weight appears once), requires_grad only:
    [{"params": [ndim >= 2], "weight_decay": weight_decay}, {"params": [ndim < 2], "weight_decay": 0.0}].
    ValueError when weight_decay < 0.
    """
    if weight_decay < 0:
        raise ValueError("weight_decay must be >= 0")
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    return [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]


def lr_at(step: int, peak_lr: float, warmup_steps: int, total_steps: int, min_lr: float) -> float:
    """Step counted from 0: peak_lr * (step + 1) / warmup_steps while step < warmup_steps; then cosine from peak_lr
    (step = warmup_steps) to min_lr (step = total_steps); min_lr afterwards. ValueError unless 0 <= warmup_steps <
    total_steps, step >= 0 and 0 <= min_lr <= peak_lr.
    """
    if not 0 <= warmup_steps < total_steps or step < 0 or not 0 <= min_lr <= peak_lr:
        raise ValueError("need 0 <= warmup_steps < total_steps, step >= 0, 0 <= min_lr <= peak_lr")
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    max_grad_norm: float,
) -> StepStats:
    """Set "lr" of every param group, model.train(), zero_grad(set_to_none=True), loss = F.cross_entropy of the
    logits (flattened, cast to at least float32) against y, backward, clip_grad_norm_(model.parameters(),
    max_grad_norm), optimizer.step(). ValueError when max_grad_norm <= 0 or lr < 0.
    """
    if max_grad_norm <= 0 or lr < 0:
        raise ValueError("need max_grad_norm > 0 and lr >= 0")
    for group in optimizer.param_groups:
        group["lr"] = lr
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    wide = logits.to(torch.promote_types(logits.dtype, torch.float32))
    loss = F.cross_entropy(wide.flatten(0, 1), y.flatten())
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return StepStats(loss=loss.item(), grad_norm=float(grad_norm))


def make_optimizer(model: nn.Module, peak_lr: float, weight_decay: float) -> torch.optim.AdamW:
    """torch.optim.AdamW(decay_param_groups(model, weight_decay), lr=peak_lr, betas=BETAS, eps=ADAM_EPS)."""
    return torch.optim.AdamW(decay_param_groups(model, weight_decay), lr=peak_lr, betas=BETAS, eps=ADAM_EPS)


def overfit_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float) -> list[float]:
    """The sanity check before any real run: make_optimizer(model, lr, 0.0), then `steps` train_step calls on the same
    (x, y) at constant lr with max_grad_norm 1.0. Returns the losses. ValueError when steps < 1.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    optimizer = make_optimizer(model, lr, 0.0)
    return [train_step(model, optimizer, x, y, lr, 1.0).loss for _ in range(steps)]


def train(model: nn.Module, tokens: torch.Tensor, config: TrainConfig) -> TrainLog:
    """g = torch.Generator().manual_seed(config.seed); optimizer = make_optimizer(model, config.peak_lr,
    config.weight_decay); for step in range(config.steps): lr = lr_at(step, peak_lr, warmup_steps, steps, min_lr),
    (x, y) = sample_windows(tokens, batch_size, context, g), train_step(...). Logs loss, lr and grad norm per step.
    ValueError when config.steps < 1.
    """
    if config.steps < 1:
        raise ValueError("steps must be >= 1")
    stream = as_token_stream(tokens)
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = make_optimizer(model, config.peak_lr, config.weight_decay)
    losses: list[float] = []
    lrs: list[float] = []
    grad_norms: list[float] = []
    for step in range(config.steps):
        lr = lr_at(step, config.peak_lr, config.warmup_steps, config.steps, config.min_lr)
        x, y = sample_windows(stream, config.batch_size, config.context, generator)
        stats = train_step(model, optimizer, x, y, lr, config.max_grad_norm)
        losses.append(stats.loss)
        lrs.append(lr)
        grad_norms.append(stats.grad_norm)
    return TrainLog(losses=losses, lrs=lrs, grad_norms=grad_norms)


def evaluate_bits(model: nn.Module, tokens: torch.Tensor, context: int, stride: int) -> EvalResult:
    """Sliding-window evaluation of the stream tokens[0..T-1]: tokens[0] (e.g. BOS) is context only, every target
    tokens[1..T-1] is scored exactly once. Window begins b = 0, stride, 2 * stride, ...: input tokens[b:e] with
    e = min(b + context, T - 1), targets tokens[b+1 : e+1]; only targets after the previous window's end are scored
    (the first window scores all of its targets); stop after the window with e = T - 1. Sum of cross-entropies (nats,
    float64) / n_scored / ln 2. Eval mode under torch.inference_mode, model mode restored even on error. ValueError
    unless 1 <= stride <= context and T >= 2.
    """
    stream = as_token_stream(tokens)
    if not 1 <= stride <= context:
        raise ValueError("need 1 <= stride <= context")
    if len(stream) < 2:
        raise ValueError("need at least two tokens")
    last = len(stream) - 1
    total = 0.0
    scored = 0
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            prev_end = 0
            for begin in range(0, last, stride):
                end = min(begin + context, last)
                n_new = end - prev_end
                logits = model(stream[None, begin:end])[0, -n_new:]
                targets = stream[end - n_new + 1 : end + 1]
                total += F.cross_entropy(logits.double(), targets, reduction="sum").item()
                scored += n_new
                prev_end = end
                if end == last:
                    break
    finally:
        model.train(was_training)
    return EvalResult(bits_per_token=total / scored / math.log(2), n_scored=scored)


if __name__ == "__main__":
    from model import ModelConfig, build_model

    config = ModelConfig(vocab_size=11, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=40)
    tokens = torch.randint(0, 11, (300,), generator=torch.Generator().manual_seed(0))
    x, y = sample_windows(tokens, 4, 16, torch.Generator().manual_seed(0))
    losses = overfit_batch(build_model(config, 0), x, y, steps=150, lr=1e-2)
    print(f"overfit one batch: {losses[0]:.3f} -> {losses[-1]:.4f} (ln V = {math.log(11):.3f})")
