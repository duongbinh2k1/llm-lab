"""Read-only, from the exercise of lesson 2: sampling responses and scoring them under a policy.

Shapes: B responses of at most T tokens after prompts of one common length P. ids is (B, P + T); everything per response
token is (B, T). A response ends with END, included in the mask; PAD fills the rest."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

PAD, END = 0, 1


@dataclass(frozen=True)
class Rollout:
    ids: torch.Tensor  # (B, P + T): prompt, response, PAD
    mask: torch.Tensor  # (B, T) bool: the response tokens, END included
    logprobs: torch.Tensor  # (B, T): log-probability of each response token when it was sampled, 0 outside the mask


def response_logprobs(policy: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, T) log-probability under policy of every response token, 0 where mask is False."""
    n_response = mask.shape[1]
    logits = policy(ids)[:, -n_response - 1 : -1]
    logprobs = F.log_softmax(logits, dim=-1).gather(-1, ids[:, -n_response:, None]).squeeze(-1)
    return logprobs.masked_fill(~mask, 0.0)


def sample_responses(
    policy: nn.Module, prompts: torch.Tensor, max_new_tokens: int, generator: torch.Generator
) -> Rollout:
    """One response per row of prompts (B, P), at temperature 1, by one torch.multinomial call per position."""
    ids = prompts.clone()
    alive = torch.ones(len(prompts), dtype=torch.bool)
    masks, logprobs = [], []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            log_p = F.log_softmax(policy(ids)[:, -1], dim=-1)
            token = torch.multinomial(log_p.exp(), 1, generator=generator)
            logprobs.append(log_p.gather(1, token).squeeze(1).masked_fill(~alive, 0.0))
            token = token.masked_fill(~alive[:, None], PAD)
            masks.append(alive)
            ids = torch.cat([ids, token], dim=1)
            alive = alive & (token.squeeze(1) != END)
    return Rollout(ids, torch.stack(masks, dim=1), torch.stack(logprobs, dim=1))


def fit_responses(policy: nn.Module, ids: torch.Tensor, mask: torch.Tensor, steps: int, lr: float) -> None:
    """Supervised start (lesson 1): full-batch AdamW steps on the mean -log-probability of the response tokens."""
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        loss = -response_logprobs(policy, ids, mask)[mask].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
