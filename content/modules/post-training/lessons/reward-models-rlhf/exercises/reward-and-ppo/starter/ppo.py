"""RLHF at toy scale: a reward model trained on preferences, then PPO with a KL penalty against the starting policy.

Shapes: B responses of at most T tokens after prompts of one common length P. ids is (B, P + T); everything per response
token (mask, log-probabilities, rewards, values, advantages) is (B, T). A response ends with END, included in the mask;
PAD fills the rest."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from model import GPT
from torch import nn

PAD, END = 0, 1
BETAS = (0.9, 0.95)
STD_EPS = 1e-8
VALUE_COEF = 0.5  # weight of the value error in the PPO loss

ScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (ids, token mask), both (B, P + T) -> scores (B,)


@dataclass(frozen=True)
class Sequences:
    ids: torch.Tensor  # (B, n)
    mask: torch.Tensor  # (B, n) bool, True on real tokens


@dataclass(frozen=True)
class RewardConfig:
    steps: int
    batch_size: int
    lr: float
    seed: int = 0


@dataclass(frozen=True)
class Rollout:
    ids: torch.Tensor  # (B, P + T): prompt, response, PAD
    mask: torch.Tensor  # (B, T) bool: the response tokens, END included
    logprobs: torch.Tensor  # (B, T): log-probability of each response token when it was sampled, 0 outside the mask


@dataclass(frozen=True)
class PPOConfig:
    iterations: int
    max_new_tokens: int
    beta: float  # weight of the KL penalty
    lr: float
    value_lr: float
    epochs: int = 4  # passes over each rollout
    clip: float = 0.2
    gamma: float = 1.0
    lam: float = 0.95
    max_grad_norm: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class PPOStats:
    score: float  # mean score of the rollout, without the penalty
    kl: float  # mean over the responses of sum_t (log pi - log pi_ref) at sampling time
    clip_fraction: float  # response tokens whose ratio is outside [1 - clip, 1 + clip], mean over the epochs


class ScalarHead(nn.Module):
    """A GPT body with one linear output per position, starting at zero. Read at the last token it is a reward model;
    read at every position it is a value model."""

    def __init__(self, body: GPT) -> None:
        super().__init__()
        self.body = body
        self.head = nn.Linear(body.config.d_model, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Provided. Mean of x over the True positions of mask."""
    return x[mask].mean()


def last_token_index(mask: torch.Tensor) -> torch.Tensor:
    """(B,) index of the rightmost True of every row, whichever side the padding is on. ValueError when a row has
    none."""
    raise NotImplementedError


def reward_scores(model: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B,) the output of model(ids), (B, n), at the last real token of every row."""
    raise NotImplementedError


def preference_loss(chosen: torch.Tensor, rejected: torch.Tensor) -> torch.Tensor:
    """Bradley-Terry: mean of -log sigmoid(chosen - rejected), finite for any difference. ValueError unless both have
    the same shape."""
    raise NotImplementedError


def preference_accuracy(chosen: torch.Tensor, rejected: torch.Tensor) -> float:
    """Fraction of pairs with chosen > rejected; a tie counts one half."""
    raise NotImplementedError


def train_reward_model(model: nn.Module, chosen: Sequences, rejected: Sequences, config: RewardConfig) -> list[float]:
    """Fit model in place on the pairs (chosen[i], rejected[i]); returns the loss of every step. AdamW(lr, BETAS, no
    weight decay); a generator seeded with config.seed; every step draws torch.randint(0, n_pairs, (batch_size,)),
    scores both sides and minimises preference_loss."""
    raise NotImplementedError


def response_logprobs(policy: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, T) log-probability under policy of every response token, 0 where mask is False. T = mask.shape[1] and the
    prompt is what comes before: the token at column P + t is predicted by the logits at column P + t - 1."""
    raise NotImplementedError


def sample_responses(
    policy: nn.Module, prompts: torch.Tensor, max_new_tokens: int, generator: torch.Generator
) -> Rollout:
    """One response per row of prompts (B, P), at temperature 1. For t = 0 .. max_new_tokens - 1, always all of them:
    one torch.multinomial(probs, 1, generator=generator) call on the whole batch; rows that have already produced END
    get PAD instead of the drawn token. The log-probabilities are those of the distribution the tokens were drawn from.
    """
    raise NotImplementedError


def penalised_rewards(
    scores: torch.Tensor, logprobs: torch.Tensor, ref_logprobs: torch.Tensor, mask: torch.Tensor, beta: float
) -> torch.Tensor:
    """(B, T) reward of every token: -beta * (logprobs - ref_logprobs) at each response token, plus the score of the
    whole response at its last one; 0 outside the mask. The sum of a row is score - beta * log(pi(y|x) / pi_ref(y|x)).
    """
    raise NotImplementedError


def gae(
    rewards: torch.Tensor, values: torch.Tensor, mask: torch.Tensor, gamma: float, lam: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantages and returns, both (B, T), 0 outside the mask. values[:, t] is V of the state before token t.

    delta_t = rewards_t + gamma * V_{t+1} - V_t and A_t = delta_t + gamma * lam * A_{t+1}, where V and A are 0 after the
    last token of a response (nothing is earned there), whatever values holds in the padding. returns = A + V.
    ValueError unless gamma and lam are in [0, 1].
    """
    raise NotImplementedError


def standardise(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(x - mean) / (std + STD_EPS) with mean and sample std (n - 1) over the masked entries; 0 outside the mask.
    Needs at least two masked entries."""
    raise NotImplementedError


def clipped_policy_loss(
    logprobs: torch.Tensor, old_logprobs: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor, clip: float
) -> torch.Tensor:
    """PPO's loss: minus the mean over the response tokens of min(rho * A, clamp(rho, 1 - clip, 1 + clip) * A), with
    rho = exp(logprobs - old_logprobs). No gradient reaches old_logprobs or advantages. ValueError when clip <= 0."""
    raise NotImplementedError


def response_values(value_model: nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, T) V of the state before each response token: the output at column P + t - 1. 0 where mask is False."""
    raise NotImplementedError


def ppo_update(
    policy: nn.Module,
    value_model: nn.Module,
    rollout: Rollout,
    rewards: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    config: PPOConfig,
) -> float:
    """config.epochs full-batch steps on one rollout; returns the clip fraction, averaged over the epochs.

    Once, without gradient and before the first step: values = response_values(...), gae(...), standardise(advantages).
    Every epoch: loss = clipped_policy_loss + VALUE_COEF * mean over the mask of (V - returns)^2, backward,
    clip_grad_norm_ on the policy and on the value model separately, step. The clip fraction of an epoch is measured
    before its step.
    """
    raise NotImplementedError


def train_ppo(
    policy: nn.Module, value_model: nn.Module, score_fn: ScoreFn, prompts: torch.Tensor, config: PPOConfig
) -> list[PPOStats]:
    """Improve policy in place for config.iterations rollouts; returns one PPOStats per rollout.

    The reference is a frozen copy of policy made before the first update. AdamW(BETAS, no weight decay) with two
    groups: policy at lr, value_model at value_lr; one generator seeded with config.seed. Iteration: sample_responses on
    all prompts; scores = score_fn(ids, token mask), where the token mask is True on the prompt and on the response;
    penalised_rewards with the rollout's log-probabilities and the reference's; ppo_update.
    """
    raise NotImplementedError


if __name__ == "__main__":
    from model import ModelConfig, build_model

    def count_sevens(ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return ((ids == 7) & mask).sum(dim=1).float()

    config = ModelConfig(vocab_size=8, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64)
    policy, value_model = build_model(config, 0), ScalarHead(build_model(config, 1))
    prompts = torch.full((64, 1), 2)
    run = PPOConfig(iterations=40, max_new_tokens=6, beta=0.1, lr=3e-3, value_lr=3e-3)
    for i, stats in enumerate(train_ppo(policy, value_model, count_sevens, prompts, run)):
        if i % 8 == 0 or i == run.iterations - 1:
            print(f"{i:3d}  score {stats.score:.2f}  KL {stats.kl:.2f}  clipped {stats.clip_fraction:.2f}")
