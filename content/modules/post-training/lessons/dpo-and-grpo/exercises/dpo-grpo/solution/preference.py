"""DPO and GRPO: the closed-form optimum of KL-regularised RL, the DPO loss it leads to, an exact check that both reach
the same distribution, and GRPO with group-normalised advantages and a per-token KL."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from rollout import Rollout, response_logprobs, sample_responses
from torch import nn

BETAS = (0.9, 0.95)
STD_EPS = 1e-4  # larger than PPO's 1e-8: a group has few rewards, often nearly equal

# (ids (B, P + T), response mask (B, T)) -> rewards (B,); unlike ScoreFn of lesson 2, the mask covers the response only
RewardFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class Pairs:
    """Preferences: row i of chosen was preferred to row i of rejected, after the same prompt. ids is (B, P + T)."""

    chosen_ids: torch.Tensor
    chosen_mask: torch.Tensor  # (B, T)
    rejected_ids: torch.Tensor
    rejected_mask: torch.Tensor  # (B, T)


@dataclass(frozen=True)
class DPOConfig:
    steps: int
    batch_size: int
    beta: float
    lr: float
    max_grad_norm: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class DPOStats:
    loss: float
    chosen_logratio: float  # mean of log pi(y_w|x) - log pi_ref(y_w|x)
    rejected_logratio: float  # mean of log pi(y_l|x) - log pi_ref(y_l|x)


@dataclass(frozen=True)
class GRPOConfig:
    iterations: int
    group_size: int  # responses per prompt
    max_new_tokens: int
    beta: float  # weight of the per-token KL
    lr: float
    epochs: int = 1  # passes over each rollout
    clip: float = 0.2
    max_grad_norm: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class GRPOStats:
    reward: float  # mean reward of the rollout
    dead_groups: float  # fraction of prompts whose responses all got the same reward: no gradient from them


def tilted_log_probs(log_ref: torch.Tensor, rewards: torch.Tensor, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """log pi*(y|x) and log Z(x) for pi*(y|x) = pi_ref(y|x) exp(r(x, y) / beta) / Z(x), over the last dimension,
    computed without leaving log space. log_ref is a normalised log-distribution over the same responses as rewards; an
    entry of -inf stays -inf. ValueError when beta <= 0.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    unnormalised = log_ref + rewards / beta
    log_z = torch.logsumexp(unnormalised, dim=-1)
    return unnormalised - log_z[..., None], log_z


def regularised_reward(log_pi: torch.Tensor, log_ref: torch.Tensor, rewards: torch.Tensor, beta: float) -> torch.Tensor:
    """J(pi) = E_pi[r] - beta * KL(pi || pi_ref), exactly, over the last dimension. A response with pi(y) = 0 adds 0."""
    pi = log_pi.exp()
    inside = rewards - beta * (log_pi - log_ref)
    return torch.where(pi > 0, pi * inside, 0.0).sum(dim=-1)


def expected_dpo_loss(
    logits: torch.Tensor, log_ref: torch.Tensor, preferred: torch.Tensor, beta: float
) -> torch.Tensor:
    """DPO with infinitely many labels, for one prompt with n possible responses. The policy is softmax(logits), (n,).

    preferred[i, j] = P(i is preferred to j). With u_i = beta * (log pi_i - log_ref_i), the mean over the ordered pairs
    i != j of -preferred[i, j] * log sigmoid(u_i - u_j).
    """
    scores = beta * (F.log_softmax(logits, dim=-1) - log_ref)
    losses = -preferred * F.logsigmoid(scores[:, None] - scores[None, :])
    n = len(logits)
    return losses.masked_fill(torch.eye(n, dtype=torch.bool), 0.0).sum() / (n * (n - 1))


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Mean over the pairs of -log sigmoid(beta * [(policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)]).
    The arguments, all (B,), are log-probabilities of WHOLE responses. No gradient reaches the reference's. ValueError
    when beta <= 0 or the shapes differ."""
    if beta <= 0 or len({t.shape for t in (policy_chosen, policy_rejected, ref_chosen, ref_rejected)}) != 1:
        raise ValueError("need beta > 0 and four tensors of one shape")
    margin = (policy_chosen - ref_chosen.detach()) - (policy_rejected - ref_rejected.detach())
    return -F.logsigmoid(beta * margin).mean()


def sequence_logprobs(policy: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B,) log pi(y|x): the sum, not the mean, of response_logprobs over the response."""
    return response_logprobs(policy, ids, mask).sum(dim=1)


def train_dpo(policy: nn.Module, pairs: Pairs, config: DPOConfig) -> list[DPOStats]:
    """DPO in place against the policy as it was at the start; returns one DPOStats per step.

    The reference log-probabilities of all pairs are computed once, before the first step. AdamW(lr, BETAS, no weight
    decay); a generator seeded with config.seed; every step draws torch.randint(0, n_pairs, (batch_size,)), then
    dpo_loss, backward, clip_grad_norm_, step. The statistics are those of the step's batch before the update.
    """
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.lr, betas=BETAS, weight_decay=0.0)
    with torch.no_grad():
        ref_chosen = sequence_logprobs(policy, pairs.chosen_ids, pairs.chosen_mask)
        ref_rejected = sequence_logprobs(policy, pairs.rejected_ids, pairs.rejected_mask)
    history = []
    for _ in range(config.steps):
        pick = torch.randint(0, len(ref_chosen), (config.batch_size,), generator=generator)
        chosen = sequence_logprobs(policy, pairs.chosen_ids[pick], pairs.chosen_mask[pick])
        rejected = sequence_logprobs(policy, pairs.rejected_ids[pick], pairs.rejected_mask[pick])
        loss = dpo_loss(chosen, rejected, ref_chosen[pick], ref_rejected[pick], config.beta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
        optimizer.step()
        history.append(
            DPOStats(
                loss.item(),
                (chosen.detach() - ref_chosen[pick]).mean().item(),
                (rejected.detach() - ref_rejected[pick]).mean().item(),
            )
        )
    return history


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """(B,) (r - mean) / (std + STD_EPS) inside each group of group_size consecutive responses (the ones of one prompt),
    with the sample standard deviation (n - 1). A group with equal rewards gets zeros. ValueError when group_size < 2 or
    does not divide B."""
    if group_size < 2 or len(rewards) % group_size:
        raise ValueError("need groups of at least 2 responses that fill the batch")
    grouped = rewards.view(-1, group_size)
    centred = grouped - grouped.mean(dim=1, keepdim=True)
    return (centred / (grouped.std(dim=1, keepdim=True) + STD_EPS)).flatten()


def per_token_kl(logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """exp(l) - l - 1 with l = ref_logprobs - logprobs, elementwise. Never negative, 0 when both agree, and its mean
    over tokens sampled from pi is KL(pi || pi_ref). Differentiated on fixed samples of pi, as grpo_loss does, its mean
    gradient is that of KL(pi_ref || pi)."""
    log_ratio = ref_logprobs - logprobs
    return torch.exp(log_ratio) - log_ratio - 1


def grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float,
    beta: float,
) -> torch.Tensor:
    """The loss of DeepSeekMath's equation 3. Per token: -min(rho * A, clamp(rho, 1 - clip, 1 + clip) * A) + beta *
    per_token_kl, with rho = exp(logprobs - old_logprobs) and A the advantage (B,) of the token's response. Then the
    mean over the tokens of each response, then the mean over the responses. Only logprobs receives a gradient.
    ValueError when clip <= 0 or beta < 0."""
    if clip <= 0 or beta < 0:
        raise ValueError("need clip > 0 and beta >= 0")
    ratio = torch.exp(logprobs - old_logprobs.detach())
    advantage = advantages.detach()[:, None]
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    per_token = -surrogate + beta * per_token_kl(logprobs, ref_logprobs.detach())
    return ((per_token * mask).sum(dim=1) / mask.sum(dim=1)).mean()


def train_grpo(policy: nn.Module, prompts: torch.Tensor, reward_fn: RewardFn, config: GRPOConfig) -> list[GRPOStats]:
    """GRPO in place against a frozen copy of policy made at the start; returns one GRPOStats per iteration.

    AdamW(lr, BETAS, no weight decay); one generator seeded with config.seed. Iteration: repeat every prompt group_size
    times in a row (repeat_interleave), sample_responses once, rewards = reward_fn(rollout.ids, rollout.mask),
    group_advantages; then config.epochs full-batch steps of grpo_loss, each with clip_grad_norm_. A group is
    dead when all its rewards are equal.
    """
    reference = copy.deepcopy(policy).requires_grad_(False)
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=config.lr, betas=BETAS, weight_decay=0.0)
    repeated = prompts.repeat_interleave(config.group_size, dim=0)
    history = []
    for _ in range(config.iterations):
        rollout = sample_responses(policy, repeated, config.max_new_tokens, generator)
        with torch.no_grad():
            rewards = reward_fn(rollout.ids, rollout.mask)
            ref_logprobs = response_logprobs(reference, rollout.ids, rollout.mask)
        advantages = group_advantages(rewards, config.group_size)
        grpo_steps(policy, rollout, ref_logprobs, advantages, optimizer, config)
        grouped = rewards.view(-1, config.group_size)
        dead = (grouped == grouped[:, :1]).all(dim=1).double().mean().item()
        history.append(GRPOStats(rewards.mean().item(), dead))
    return history


def grpo_steps(
    policy: nn.Module,
    rollout: Rollout,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    config: GRPOConfig,
) -> None:
    """Provided. The config.epochs optimizer steps on one rollout."""
    for _ in range(config.epochs):
        logprobs = response_logprobs(policy, rollout.ids, rollout.mask)
        loss = grpo_loss(logprobs, rollout.logprobs, ref_logprobs, advantages, rollout.mask, config.clip, config.beta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
        optimizer.step()


if __name__ == "__main__":
    from model import ModelConfig, build_model
    from rollout import END, fit_responses

    log_ref = torch.tensor([0.5, 0.3, 0.2]).log()
    rewards = torch.tensor([0.0, 1.0, 2.0])
    log_pi, log_z = tilted_log_probs(log_ref, rewards, beta=1.0)
    print("optimum", [round(p, 3) for p in log_pi.exp().tolist()], f"log Z {log_z:.3f}")

    def shifted(tokens: torch.Tensor, by: torch.Tensor | int) -> torch.Tensor:
        """The tokens 2..7 as a ring."""
        return (tokens - 2 + by) % 6 + 2

    def names_the_next_token(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Reward 1 for answering with the token after the prompt's only token and stopping there."""
        return ((ids[:, 1] == shifted(ids[:, 0], 1)) & (mask.sum(dim=1) == 2)).float()

    policy = build_model(ModelConfig(vocab_size=8, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64), 0)
    prompts = torch.arange(2, 8)[:, None]
    asked = prompts.repeat_interleave(3, dim=0)
    answers = shifted(asked, torch.tensor([1, 2, 3]).repeat(6)[:, None])  # right one time in three
    demonstrations = torch.cat([asked, answers, torch.full_like(asked, END)], dim=1)
    fit_responses(policy, demonstrations, torch.ones(18, 2, dtype=torch.bool), steps=200, lr=3e-3)
    run = GRPOConfig(iterations=30, group_size=16, max_new_tokens=3, beta=0.0, lr=1e-3)
    for i, stats in enumerate(train_grpo(policy, prompts, names_the_next_token, run)):
        if i % 5 == 0 or i == run.iterations - 1:
            print(f"{i:3d}  reward {stats.reward:.2f}  dead groups {stats.dead_groups:.2f}")
