"""Supervised fine-tuning on conversations: rendering a chat to token ids with the exact mask of what the assistant
says, shifted labels, padding and packing, the masked loss, the training loop, and an evaluation that knows about
stopping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from tokenizer import PAD
from torch import nn

IGNORE_INDEX = -100
ROLES = ("system", "user", "assistant")
BETAS = (0.9, 0.95)

Weighting = Literal["token", "example"]


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Rendered:
    ids: tuple[int, ...]
    assistant_mask: tuple[bool, ...]  # True for the tokens the assistant must produce itself


@dataclass(frozen=True)
class Example:
    ids: tuple[int, ...]
    labels: tuple[int, ...]  # labels[t] is the target of the logits at t, or IGNORE_INDEX


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor  # (rows, n), PAD on the right
    labels: torch.Tensor  # (rows, n), IGNORE_INDEX where nothing is learned
    segments: torch.Tensor  # (rows, n), 1, 2, ... for the examples of a row in order, 0 for padding


@dataclass(frozen=True)
class SFTConfig:
    epochs: int
    batch_size: int  # examples per update
    micro_batch_size: int  # examples per forward/backward; gradients are accumulated over the batch
    peak_lr: float
    warmup_steps: int = 0
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class Reply:
    ids: tuple[int, ...]  # the generated tokens before IM_END
    stopped: bool  # whether the model produced IM_END within the budget


@dataclass(frozen=True)
class ChatReport:
    exact_match: float  # stopped, and the whole reply equals the expected one
    prefix_match: float  # the reply starts with the expected one, stopped or not
    stop_rate: float


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Provided. Linear warmup to 1 in warmup_steps, then cosine to 0 at total_steps. Steps count from 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))


def check_roles(messages: Sequence[Message]) -> None:
    """Provided. ValueError unless messages are an optional system turn, then user, assistant, user, ... in turn."""
    turns = [m.role for m in messages]
    if turns[:1] == ["system"]:
        turns = turns[1:]
    if not turns or any(role != ("user", "assistant")[i % 2] for i, role in enumerate(turns)):
        raise ValueError(f"roles must be [system,] user, assistant, user, ...; got {[m.role for m in messages]}")


def render_chat(messages: Sequence[Message], add_generation_prompt: bool = False) -> Rendered:
    """ChatML ids of a conversation and the mask of the assistant's own tokens.

    A turn is IM_START, encode(role + "\\n"), encode(content), IM_END, encode("\\n"). The mask is True exactly on the
    content and the IM_END of assistant turns: not on their header, which the caller writes at inference, and not on the
    newline after IM_END, because generation has already stopped there. With add_generation_prompt the header of a new
    assistant turn is appended (mask False). ValueError for a wrong order of roles (check_roles), or when
    add_generation_prompt is set and the last turn is not the user's.
    """
    raise NotImplementedError


def build_example(messages: Sequence[Message], max_length: int) -> Example | None:
    """A training example of at most max_length tokens: render_chat, keep the first max_length tokens, then
    labels[t] = ids[t + 1] when token t + 1 is the assistant's, else IGNORE_INDEX; the last label is always
    IGNORE_INDEX. None when no label is left, so that the caller drops the example. ValueError when max_length < 1.
    """
    raise NotImplementedError


def stack_rows(rows: Sequence[Sequence[Example]]) -> Batch:
    """Provided. Lay the examples of each row one after the other and pad the rows on the right to the longest one."""
    n = max(sum(len(e.ids) for e in row) for row in rows)
    ids = torch.full((len(rows), n), PAD)
    labels = torch.full((len(rows), n), IGNORE_INDEX)
    segments = torch.zeros(len(rows), n, dtype=torch.long)
    for i, row in enumerate(rows):
        start = 0
        for number, example in enumerate(row, start=1):
            end = start + len(example.ids)
            ids[i, start:end] = torch.tensor(example.ids)
            labels[i, start:end] = torch.tensor(example.labels)
            segments[i, start:end] = number
            start = end
    return Batch(ids, labels, segments)


def collate(examples: Sequence[Example]) -> Batch:
    """One example per row, in order, padded on the right to the longest one. ValueError when examples is empty."""
    raise NotImplementedError


def pack(examples: Sequence[Example], max_length: int) -> Batch:
    """Several whole examples per row. First fit: each example, in the given order, goes to the first row where the
    total stays <= max_length, or opens a new row. Rows are padded to the longest row. ValueError when examples is empty
    or one of them is longer than max_length.
    """
    raise NotImplementedError


def summed_nll(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Sum of -log p(label) over the labels that are not IGNORE_INDEX, and how many there are. labels are already
    shifted: labels[:, t] belongs to logits[:, t]. (0, 0) when every label is ignored; the 0 still backpropagates."""
    raise NotImplementedError


def sft_loss(logits: torch.Tensor, batch: Batch, weighting: Weighting) -> torch.Tensor:
    """Mean loss of a batch. "token": every labelled token weighs the same. "example": every example weighs the same,
    i.e. the mean over the examples of their own mean loss per labelled token, whether they share a row or not. Examples
    without labels do not count. ValueError when no token is labelled, or for another weighting.
    """
    raise NotImplementedError


def train_sft(model: nn.Module, examples: Sequence[Example], config: SFTConfig) -> list[float]:
    """Fine-tune model in place on padded batches with the "token" weighting; returns the loss of every update.

    AdamW(model.parameters(), lr=peak_lr, betas=BETAS, weight_decay), model.train(). generator seeded with config.seed;
    each epoch visits torch.randperm(len(examples), generator=generator) in blocks of batch_size, the last block may be
    smaller. The learning rate of update s is peak_lr * lr_factor(s, warmup_steps, total updates). A block is split, in
    order, into micro-batches of micro_batch_size; each is collated and its summed_nll divided by the number of labels
    of the WHOLE block before backward, so the update does not depend on micro_batch_size. Then clip_grad_norm_ and
    step. The recorded loss is the block's mean loss per label. ValueError when examples is empty.
    """
    raise NotImplementedError


def generate_reply(model: nn.Module, prompt_ids: Sequence[int], max_new_tokens: int) -> Reply:
    """Greedy decoding from prompt_ids (one conversation, ending with a generation prompt), at most max_new_tokens
    tokens, stopping as soon as IM_END is produced; IM_END is not part of the reply but uses up one token of the budget.
    """
    raise NotImplementedError


def evaluate_chat(model: nn.Module, conversations: Sequence[Sequence[Message]], max_new_tokens: int) -> ChatReport:
    """Score greedy replies. Each conversation ends with the expected assistant turn; the prompt is everything before
    it, rendered with a generation prompt. Rates over the conversations. The model's training mode is restored.
    ValueError when conversations is empty or one of them does not end with an assistant turn.
    """
    raise NotImplementedError


if __name__ == "__main__":
    from model import ModelConfig, build_model
    from tokenizer import VOCAB_SIZE, decode

    def chat(question: str, answer: str) -> list[Message]:
        return [Message("user", question), Message("assistant", answer)]

    print(decode(render_chat(chat("say b", "b")).ids))
    letters = "abcdefgh"
    data = [chat(f"say {c}", c * 2) for c in letters]
    train = [e for e in (build_example(c, 64) for c in data) if e is not None]
    model = build_model(ModelConfig(VOCAB_SIZE, 32, 2, 2, 1, 80), seed=0)
    losses = train_sft(model, train, SFTConfig(epochs=60, batch_size=4, micro_batch_size=2, peak_lr=5e-3))
    print(f"loss {losses[0]:.2f} -> {losses[-1]:.3f}", evaluate_chat(model, data, max_new_tokens=6))
