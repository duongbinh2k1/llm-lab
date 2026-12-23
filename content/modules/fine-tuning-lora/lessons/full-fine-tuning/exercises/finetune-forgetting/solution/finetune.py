"""Fine-tuning a pre-trained GPT without losing what it knew: loading a checkpoint with a grown vocabulary, freezing,
layer-wise learning-rate decay, the L2-SP penalty, rehearsal batches, the fine-tuning loop that scores both domains,
choosing a checkpoint under a forgetting budget, and interpolating between the two sets of weights (WiSE-FT)."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

BETAS = (0.9, 0.95)
ADAM_EPS = 1e-8
RESIZABLE = ("embed.weight", "lm_head.weight")  # one row per token: may gain rows when the vocabulary grows


@dataclass(frozen=True)
class LoadReport:
    missing: tuple[str, ...]  # keys of the model that kept their initial value, in model order
    resized: tuple[str, ...]  # keys that gained rows, in model order


@dataclass(frozen=True)
class FinetuneConfig:
    steps: int
    batch_size: int
    context: int
    peak_lr: float
    warmup_steps: int
    n_source: int = 0  # rows of every batch drawn from the source domain (rehearsal)
    layer_decay: float = 1.0
    weight_decay: float = 0.0
    l2_sp: float = 0.0  # strength of the pull toward the starting weights
    max_grad_norm: float = 1.0
    eval_every: int = 50
    seed: int = 0


@dataclass(frozen=True)
class EvalPoint:
    step: int  # number of updates already done
    target_bits: float
    source_bits: float


def evaluate_bits(model: nn.Module, tokens: torch.Tensor, context: int) -> float:
    """Provided. Bits per token of tokens[1:], in consecutive windows of `context` inputs. The mode is restored."""
    was_training = model.training
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for begin in range(0, len(tokens) - 1, context):
            x = tokens[begin : begin + context + 1]
            logits = model(x[None, :-1])[0]
            total += F.cross_entropy(logits.double(), x[1:], reduction="sum").item()
    model.train(was_training)
    return total / (len(tokens) - 1) / math.log(2)


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Provided. Linear warmup to 1 in warmup_steps, then cosine to 0 at total_steps. Steps count from 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))


def sample_windows(
    tokens: torch.Tensor, batch_size: int, context: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Provided (section 8.7). One torch.randint call; inputs and targets shifted by one, (batch_size, context)."""
    starts = torch.randint(0, len(tokens) - context, (batch_size,), generator=generator)
    windows = tokens[starts[:, None] + torch.arange(context + 1)]
    return windows[:, :-1], windows[:, 1:]


def load_pretrained(
    model: nn.Module, state: Mapping[str, torch.Tensor], allow_missing: Collection[str] = ()
) -> LoadReport:
    """Copy a checkpoint into model, all or nothing. Every key of state must exist in the model, every key of the model
    must be in state or in allow_missing (it then keeps its value), and shapes must agree, with one exception: a
    RESIZABLE matrix may have MORE rows in the model than in state; its first rows are copied and each new row is the
    mean of the checkpoint's rows. Anything else raises RuntimeError with the model unchanged.
    The model and the checkpoint are assumed to tie their embeddings the same way; this is not checked.
    """
    own = model.state_dict()
    unexpected = [k for k in state if k not in own]
    missing = [k for k in own if k not in state]
    if unexpected or set(missing) - set(allow_missing):
        raise RuntimeError(f"unexpected keys {unexpected}, missing keys {missing}")
    new: dict[str, torch.Tensor] = {}
    resized = []
    for key, current in own.items():
        if key not in state:
            continue
        value = state[key]
        if value.shape != current.shape:
            grows = (
                key in RESIZABLE
                and value.ndim == 2
                and value.shape[1] == current.shape[1]
                and value.shape[0] < current.shape[0]
            )
            if not grows:
                raise RuntimeError(f"{key}: checkpoint {tuple(value.shape)}, model {tuple(current.shape)}")
            extra = value.mean(dim=0, keepdim=True).expand(current.shape[0] - value.shape[0], -1)
            value = torch.cat([value, extra])
            resized.append(key)
        new[key] = value
    model.load_state_dict(new, strict=False)
    return LoadReport(missing=tuple(missing), resized=tuple(resized))


def freeze_except(model: nn.Module, prefixes: Collection[str]) -> int:
    """Set requires_grad on every parameter: True exactly when its name equals a prefix or starts with prefix + ".".
    Returns the number of trainable values. ValueError, with nothing changed, when a prefix matches no name of
    model.named_parameters() (as "lm_head" does when the head is tied: the matrix is listed as embed.weight).
    """
    named = list(model.named_parameters())

    def matches(name: str, prefix: str) -> bool:
        return name == prefix or name.startswith(prefix + ".")

    unmatched = [p for p in prefixes if not any(matches(name, p) for name, _ in named)]
    if unmatched:
        raise ValueError(f"no parameter under {unmatched}")
    for name, param in named:
        param.requires_grad_(any(matches(name, p) for p in prefixes))
    return sum(p.numel() for _, p in named if p.requires_grad)


def layer_index(name: str, n_layers: int) -> int:
    """Depth of a parameter: 0 for embed.*, i + 1 for blocks.i.*, n_layers + 1 for the rest (norm, lm_head)."""
    parts = name.split(".")
    if parts[0] == "embed":
        return 0
    return int(parts[1]) + 1 if parts[0] == "blocks" else n_layers + 1


def llrd_param_groups(
    model: nn.Module, n_layers: int, peak_lr: float, layer_decay: float, weight_decay: float
) -> list[dict[str, object]]:
    """Parameter groups with layer-wise learning-rate decay. A parameter at depth l gets
    peak_lr * layer_decay ** (n_layers + 1 - l). One group per (depth, decayed or not) that is not empty, ordered by
    depth and, within a depth, decayed first; keys "params", "peak_lr", "lr" (both that rate) and "weight_decay"
    (weight_decay when ndim >= 2, else 0.0). Only parameters with requires_grad, each once, in named_parameters() order.
    ValueError unless 0 < layer_decay <= 1.
    """
    if not 0 < layer_decay <= 1:
        raise ValueError("need 0 < layer_decay <= 1")
    buckets: dict[tuple[int, bool], list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            buckets.setdefault((layer_index(name, n_layers), param.ndim < 2), []).append(param)
    groups: list[dict[str, object]] = []
    for depth, no_decay in sorted(buckets):
        lr = peak_lr * layer_decay ** (n_layers + 1 - depth)
        groups.append(
            {
                "params": buckets[depth, no_decay],
                "peak_lr": lr,
                "lr": lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
            }
        )
    return groups


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    """Detached copies of the trainable parameters, by name: the reference point of L2-SP."""
    return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}


def l2_sp_penalty(model: nn.Module, reference: Mapping[str, torch.Tensor], alpha: float, beta: float) -> torch.Tensor:
    """alpha / 2 * sum ||p - reference[name]||^2 over the trainable parameters found in reference, plus
    beta / 2 * sum ||p||^2 over the trainable parameters that are not (new ones have no starting point). A scalar tensor
    that backpropagates into the parameters, not into reference.
    """
    total = torch.zeros(())
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in reference:
            total = total + alpha / 2 * (param - reference[name].detach()).pow(2).sum()
        else:
            total = total + beta / 2 * param.pow(2).sum()
    return total


def mixed_batch(
    target: torch.Tensor,
    source: torch.Tensor | None,
    batch_size: int,
    n_source: int,
    context: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A rehearsal batch: batch_size - n_source target windows, then n_source source windows, by at most two
    sample_windows calls in that order with the same generator (none for a domain with 0 rows). ValueError unless
    0 <= n_source <= batch_size, or when n_source > 0 without a source.
    """
    if not 0 <= n_source <= batch_size or (n_source > 0 and source is None):
        raise ValueError("need 0 <= n_source <= batch_size, and a source to rehearse")
    parts = []
    if batch_size - n_source > 0:
        parts.append(sample_windows(target, batch_size - n_source, context, generator))
    if n_source > 0 and source is not None:
        parts.append(sample_windows(source, n_source, context, generator))
    return torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts])


def finetune(
    model: nn.Module,
    n_layers: int,
    target: torch.Tensor,
    target_eval: torch.Tensor,
    source_eval: torch.Tensor,
    config: FinetuneConfig,
    source: torch.Tensor | None = None,
) -> list[EvalPoint]:
    """Fine-tune the trainable parameters of model in place and score both domains on the way.

    generator = torch.Generator().manual_seed(config.seed); AdamW(llrd_param_groups(...), betas=BETAS, eps=ADAM_EPS);
    reference = snapshot(model) before the first step; model.train() before the loop. Step s = 0, 1, ...: every group's "lr" = its "peak_lr" *
    lr_factor(s, warmup_steps, steps); mixed_batch; loss = mean cross-entropy, plus l2_sp_penalty(model, reference,
    l2_sp, 0.0) when l2_sp > 0; backward; clip_grad_norm_ over the trainable parameters; step. An EvalPoint is recorded
    before the first step (step 0), after every eval_every updates, and after the last one (once). ValueError when
    steps < 1 or eval_every < 1.
    """
    if config.steps < 1 or config.eval_every < 1:
        raise ValueError("need steps >= 1 and eval_every >= 1")

    def score(step: int) -> EvalPoint:
        return EvalPoint(
            step, evaluate_bits(model, target_eval, config.context), evaluate_bits(model, source_eval, config.context)
        )

    generator = torch.Generator().manual_seed(config.seed)
    groups = llrd_param_groups(model, n_layers, config.peak_lr, config.layer_decay, config.weight_decay)
    optimizer = torch.optim.AdamW(groups, betas=BETAS, eps=ADAM_EPS)
    trainable = [p for p in model.parameters() if p.requires_grad]
    reference = snapshot(model)
    history = [score(0)]
    model.train()
    for step in range(config.steps):
        for group in optimizer.param_groups:
            group["lr"] = group["peak_lr"] * lr_factor(step, config.warmup_steps, config.steps)
        x, y = mixed_batch(target, source, config.batch_size, config.n_source, config.context, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if config.l2_sp > 0:
            loss = loss + l2_sp_penalty(model, reference, config.l2_sp, 0.0)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
        optimizer.step()
        if (step + 1) % config.eval_every == 0 or step + 1 == config.steps:
            history.append(score(step + 1))
    return history


def select_checkpoint(history: Sequence[EvalPoint], max_forgetting: float) -> EvalPoint:
    """The point with the lowest target_bits among those whose source_bits is at most history[0].source_bits +
    max_forgetting; the earliest one on a tie. ValueError when history is empty or max_forgetting < 0.
    """
    if not history or max_forgetting < 0:
        raise ValueError("need a non-empty history and max_forgetting >= 0")
    limit = history[0].source_bits + max_forgetting
    return min((p for p in history if p.source_bits <= limit), key=lambda p: (p.target_bits, p.step))


def interpolate_weights(
    base: Mapping[str, torch.Tensor], tuned: Mapping[str, torch.Tensor], alpha: float
) -> dict[str, torch.Tensor]:
    """(1 - alpha) * base + alpha * tuned for every key, as new tensors in base's dtype: alpha = 0 is the base model.
    Tensors that are not floating point are copied from tuned. ValueError unless 0 <= alpha <= 1 and both have the same
    keys and shapes.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if base.keys() != tuned.keys() or any(base[k].shape != tuned[k].shape for k in base):
        raise ValueError("the two state dicts do not match")
    return {
        k: ((1 - alpha) * v + alpha * tuned[k]).to(v.dtype) if v.is_floating_point() else tuned[k].clone()
        for k, v in base.items()
    }


if __name__ == "__main__":
    from model import ModelConfig, build_model

    def periodic(step: int, seed: int) -> torch.Tensor:
        noise = torch.randint(0, 2, (2000,), generator=torch.Generator().manual_seed(seed))
        return (torch.arange(2000) * step + noise) % 11

    config = ModelConfig(vocab_size=11, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=40)
    model = build_model(config, 0)
    source, target = periodic(1, 0), periodic(3, 1)
    run = FinetuneConfig(steps=150, batch_size=8, context=16, peak_lr=1e-2, warmup_steps=5)
    print("pre-training:", finetune(model, 2, source, target[:500], source[:500], run)[-1])
    print("fine-tuning: ", finetune(model, 2, target, target[:500], source[:500], run)[-1])
