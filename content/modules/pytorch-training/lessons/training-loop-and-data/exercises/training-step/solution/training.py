"""Padding collate, token-weighted gradient accumulation, evaluation and length-grouped batching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

IGNORE_INDEX = -100


@dataclass(frozen=True)
class Batch:
    input_ids: torch.Tensor  # (B, T) int64, right-padded with pad_id
    attention_mask: torch.Tensor  # (B, T) bool, True on real tokens
    labels: torch.Tensor  # (B, T) int64, next token or ignore_index on padding


@dataclass(frozen=True)
class StepResult:
    loss: float  # mean cross-entropy over every target token of the step
    grad_norm: float  # global L2 norm of the gradient before clipping
    n_tokens: int  # number of target tokens in the step


@dataclass(frozen=True)
class EvalResult:
    loss: float  # mean cross-entropy over every target token
    perplexity: float  # exp(loss)
    n_tokens: int


def as_sequence(name: str, seq: object) -> torch.Tensor:
    """A 1-D int64 copy of seq with at least 2 tokens; ValueError otherwise."""
    tokens = torch.tensor(seq, dtype=torch.int64) if not isinstance(seq, torch.Tensor) else seq.clone().long()
    if tokens.ndim != 1 or tokens.numel() < 2:
        raise ValueError(f"{name} must be a 1-D sequence of at least 2 token ids")
    return tokens


def pad_collate(sequences: Sequence[object], pad_id: int, ignore_index: int = IGNORE_INDEX) -> Batch:
    """Turn token sequences into a next-token batch. For a sequence s of length n: inputs are s[:-1], labels s[1:]
    (n - 1 positions). T is the largest n - 1 in the batch; shorter rows are right-padded: input_ids with pad_id,
    labels with ignore_index, attention_mask False. ValueError for an empty batch or a sequence shorter than 2.
    """
    if len(sequences) == 0:
        raise ValueError("empty batch")
    rows = [as_sequence(f"sequences[{i}]", s) for i, s in enumerate(sequences)]
    width = max(r.numel() for r in rows) - 1
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.int64)
    labels = torch.full((len(rows), width), ignore_index, dtype=torch.int64)
    attention_mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, row in enumerate(rows):
        n = row.numel() - 1
        input_ids[i, :n] = row[:-1]
        labels[i, :n] = row[1:]
        attention_mask[i, :n] = True
    return Batch(input_ids, attention_mask, labels)


def token_loss_sum(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = IGNORE_INDEX
) -> tuple[torch.Tensor, int]:
    """(sum of the cross-entropy over the positions whose label is not ignore_index, number of those positions).
    logits (B, T, V), labels (B, T). ValueError on mismatched shapes.
    """
    if logits.ndim != 3 or logits.shape[:2] != labels.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} do not match")
    total = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=ignore_index, reduction="sum")
    return total, int((labels != ignore_index).sum())


def accumulation_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, micro_batches: Sequence[Batch], max_grad_norm: float
) -> StepResult:
    """One optimizer step over several micro-batches, equivalent to one step on their concatenation.

    N = total number of target tokens over all micro-batches (counted before any forward). Zero the gradients
    (set_to_none=True), then for each micro-batch: logits = model(input_ids), backward of token_loss_sum / N.
    Then grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm) and optimizer.step().
    ValueError if micro_batches is empty, N == 0 or max_grad_norm <= 0.
    """
    if len(micro_batches) == 0:
        raise ValueError("no micro-batches")
    if max_grad_norm <= 0:
        raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")
    n_tokens = sum(int((b.labels != IGNORE_INDEX).sum()) for b in micro_batches)
    if n_tokens == 0:
        raise ValueError("the step has no target tokens")
    optimizer.zero_grad(set_to_none=True)
    loss_total = 0.0
    for batch in micro_batches:
        loss_sum, _ = token_loss_sum(model(batch.input_ids), batch.labels)
        (loss_sum / n_tokens).backward()
        loss_total += loss_sum.item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return StepResult(loss_total / n_tokens, float(grad_norm), n_tokens)


def evaluate(model: nn.Module, batches: Sequence[Batch]) -> EvalResult:
    """Token-weighted mean loss over all batches: sum of token_loss_sum / total tokens, run in eval mode under
    torch.inference_mode(). The model's previous training flag is restored, also on error. ValueError if there
    are no target tokens.
    """
    was_training = model.training
    model.eval()
    try:
        total, count = 0.0, 0
        with torch.inference_mode():
            for batch in batches:
                loss_sum, n = token_loss_sum(model(batch.input_ids), batch.labels)
                total += loss_sum.item()
                count += n
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("no target tokens to evaluate")
    loss = total / count
    return EvalResult(loss, math.exp(loss), count)


def make_loader(sequences: Sequence[object], batch_size: int, seed: int, pad_id: int) -> DataLoader:
    """A shuffling DataLoader over sequences whose order depends only on seed: batch_size, shuffle=True,
    generator=torch.Generator().manual_seed(seed), collate_fn = pad_collate with pad_id, num_workers=0,
    drop_last=False. ValueError if batch_size < 1.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return DataLoader(
        list(sequences),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=partial(pad_collate, pad_id=pad_id),
    )


def length_grouped_batches(lengths: Sequence[int], batch_size: int, seed: int) -> list[list[int]]:
    """Batches of indices with similar lengths: sort the indices by length (ascending, stable), cut them into
    consecutive chunks of batch_size (the last may be smaller), then shuffle the order of the chunks with
    torch.randperm(n_chunks, generator=torch.Generator().manual_seed(seed)). ValueError if batch_size < 1 or a
    length is < 0.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if any(n < 0 for n in lengths):
        raise ValueError("lengths must be >= 0")
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    perm = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(seed)).tolist()
    return [chunks[j] for j in perm]


def padding_fraction(lengths: Sequence[int], batches: Sequence[Sequence[int]]) -> float:
    """Fraction of padded slots when each batch is padded to its longest member:
    1 - sum(lengths) / sum(len(batch) * max length in batch), over the given batches. ValueError for an empty
    batch, an index out of range, or no slots at all.
    """
    used, slots = 0, 0
    for batch in batches:
        if len(batch) == 0:
            raise ValueError("empty batch")
        if any(i < 0 or i >= len(lengths) for i in batch):
            raise ValueError("index out of range")
        sizes = [lengths[i] for i in batch]
        used += sum(sizes)
        slots += len(sizes) * max(sizes)
    if slots == 0:
        raise ValueError("no slots")
    return 1.0 - used / slots
