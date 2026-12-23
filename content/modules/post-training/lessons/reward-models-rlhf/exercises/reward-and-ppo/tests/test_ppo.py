import copy
import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from model import ModelConfig, build_model
from ppo import (
    BETAS,
    END,
    PAD,
    PPOConfig,
    RewardConfig,
    Rollout,
    ScalarHead,
    Sequences,
    clipped_policy_loss,
    gae,
    last_token_index,
    penalised_rewards,
    ppo_update,
    preference_accuracy,
    preference_loss,
    response_logprobs,
    response_values,
    reward_scores,
    sample_responses,
    standardise,
    train_ppo,
    train_reward_model,
)
from torch import nn

torch.set_num_threads(1)
V, BOS = 7, 2
TINY = ModelConfig(vocab_size=V, d_model=24, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=48)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def random_mask(batch, n, seed=0):
    """Prefix masks: every response has 1..n tokens, and both extremes appear."""
    lengths = torch.randint(1, n + 1, (batch,), generator=gen(seed))
    lengths[0], lengths[1] = 1, n
    return torch.arange(n) < lengths[:, None]


class FixedPolicy(nn.Module):
    """A policy that ignores its input: the same next-token distribution everywhere."""

    def __init__(self, probs):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor(probs).log())

    def forward(self, ids, segments=None):
        return self.logits.expand(*ids.shape, -1)


# ---------------------------------------------------------------- the scalar head
def test_scalar_head_starts_at_zero_and_reads_the_final_states():
    model = ScalarHead(build_model(TINY, 0))
    ids = torch.randint(0, V, (3, 5), generator=gen())
    assert model(ids).shape == (3, 5) and torch.equal(model(ids), torch.zeros(3, 5))
    with torch.no_grad():
        model.head.weight.copy_(torch.arange(24.0)[None])
    assert torch.allclose(model(ids), model.body.hidden(ids) @ torch.arange(24.0), atol=1e-3)


def test_last_token_index_works_for_padding_on_either_side():
    mask = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1], [1, 0, 0, 0, 0], [0, 1, 1, 0, 0]]).bool()
    assert last_token_index(mask).tolist() == [2, 4, 0, 2]


def test_last_token_index_rejects_an_empty_row():
    with pytest.raises(ValueError):
        last_token_index(torch.tensor([[True, False], [False, False]]))


def test_reward_does_not_depend_on_right_padding():
    model = ScalarHead(build_model(TINY, 0))
    nn.init.normal_(model.head.weight, generator=gen(1))
    ids = torch.randint(2, V, (1, 4), generator=gen())
    padded = torch.cat([ids, torch.full((1, 3), PAD)], dim=1)
    short = reward_scores(model, ids, torch.ones(1, 4, dtype=torch.bool))
    long = reward_scores(model, padded, torch.arange(7)[None] < 4)
    assert short.shape == (1,) and torch.allclose(short, long, atol=1e-5)
    assert torch.allclose(short, model(ids)[:, 3], atol=1e-5)


# ---------------------------------------------------------------- the preference loss
def test_preference_loss_values():
    chosen, rejected = torch.tensor([1.0, 0.0, -2.0]), torch.tensor([0.0, 0.0, 1.0])
    by_hand = [-math.log(1 / (1 + math.exp(-d))) for d in (1.0, 0.0, -3.0)]
    assert preference_loss(chosen, rejected).item() == pytest.approx(sum(by_hand) / 3, rel=1e-6)
    assert preference_loss(torch.zeros(4), torch.zeros(4)).item() == pytest.approx(math.log(2))


def test_preference_loss_is_finite_for_huge_differences():
    chosen = torch.tensor([-1000.0, 1000.0], requires_grad=True)
    loss = preference_loss(chosen, torch.zeros(2))
    loss.backward()
    assert loss.item() == pytest.approx(500.0) and torch.allclose(chosen.grad, torch.tensor([-0.5, 0.0]))


def test_preference_loss_gradient_is_the_probability_of_the_wrong_order():
    chosen = torch.randn(6, generator=gen(0), requires_grad=True)
    rejected = torch.randn(6, generator=gen(1), requires_grad=True)
    preference_loss(chosen, rejected).backward()
    wrong = torch.sigmoid(rejected - chosen).detach() / 6
    assert torch.allclose(chosen.grad, -wrong, atol=1e-6) and torch.allclose(rejected.grad, wrong, atol=1e-6)


def test_preference_loss_needs_pairs():
    with pytest.raises(ValueError):
        preference_loss(torch.zeros(3), torch.zeros(1))


def test_accuracy_counts_ties_as_half():
    chosen, rejected = torch.tensor([1.0, 0.0, 2.0, 2.0]), torch.tensor([0.0, 1.0, 2.0, 1.0])
    assert preference_accuracy(chosen, rejected) == pytest.approx(0.625)


def preference_data(n, seed):
    """Whoever has more sixes is preferred; equal counts are skipped."""
    ids = torch.randint(3, V, (4 * n, 2, 5), generator=gen(seed))
    lengths = torch.randint(2, 6, (4 * n, 2), generator=gen(seed + 1))
    mask = torch.arange(5) < lengths[..., None]
    ids = torch.where(mask, ids, PAD)
    sixes = (ids == 6).sum(-1)
    keep = (sixes[:, 0] != sixes[:, 1]).nonzero().flatten()[:n]
    best = sixes[keep].argmax(1)
    chosen, rejected = (Sequences(ids[keep, side], mask[keep, side]) for side in (best, 1 - best))
    return chosen, rejected


def test_reward_training_matches_a_reference_loop():
    chosen, rejected = preference_data(40, 0)
    mine, other = ScalarHead(build_model(TINY, 1)), ScalarHead(build_model(TINY, 1))
    losses = train_reward_model(mine, chosen, rejected, RewardConfig(steps=5, batch_size=8, lr=2e-3, seed=3))
    optimizer = torch.optim.AdamW(other.parameters(), lr=2e-3, betas=BETAS, weight_decay=0.0)
    generator = gen(3)
    for loss in losses:
        pick = torch.randint(0, 40, (8,), generator=generator)
        scores = []
        for side in (chosen, rejected):
            last = side.mask[pick].sum(1) - 1
            scores.append(other(side.ids[pick])[torch.arange(8), last])
        reference = F.softplus(scores[1] - scores[0]).mean()
        assert loss == pytest.approx(reference.item(), abs=1e-4)
        optimizer.zero_grad()
        reference.backward()
        optimizer.step()
    assert losses[0] == pytest.approx(math.log(2), abs=1e-6)  # the head starts at zero


def test_the_reward_model_generalises_to_new_pairs():
    model = ScalarHead(build_model(TINY, 0))
    train_reward_model(model, *preference_data(400, 0), RewardConfig(steps=250, batch_size=32, lr=3e-3))
    chosen, rejected = preference_data(300, 50)
    with torch.no_grad():
        sides = [reward_scores(model, side.ids, side.mask) for side in (chosen, rejected)]
    assert preference_accuracy(*sides) > 0.85


# ---------------------------------------------------------------- sampling and log-probabilities
def test_response_logprobs_match_a_token_by_token_reference():
    model = build_model(TINY, 2)
    ids = torch.randint(0, V, (4, 7), generator=gen())
    mask = random_mask(4, 5)
    got = response_logprobs(model, ids, mask)
    assert got.shape == (4, 5)
    for i, t in itertools.product(range(4), range(5)):
        column = 2 + t
        expected = model(ids[i : i + 1, :column])[0, -1].log_softmax(-1)[ids[i, column]].item() if mask[i, t] else 0.0
        assert got[i, t].item() == pytest.approx(expected, abs=1e-4)


def test_sampling_follows_the_exact_procedure():
    model, prompts = build_model(TINY, 0), torch.tensor([[BOS, 3], [BOS, 4], [BOS, 5]])
    rollout = sample_responses(model, prompts, 6, gen(4))
    generator, ids, done = gen(4), prompts, [False] * 3
    for t in range(6):
        drawn = torch.multinomial(model(ids)[:, -1].softmax(-1), 1, generator=generator)
        for i in range(3):
            assert rollout.mask[i, t].item() is not done[i]
            if done[i]:
                drawn[i] = PAD
            done[i] = done[i] or drawn[i].item() == END
        ids = torch.cat([ids, drawn], dim=1)
    assert torch.equal(rollout.ids, ids)


def test_a_response_is_a_prefix_that_ends_with_end():
    policy = FixedPolicy([0.0, 0.3, 0.1, 0.2, 0.2, 0.1, 0.1])
    rollout = sample_responses(policy, torch.full((200, 2), BOS), 5, gen())
    assert rollout.ids.shape == (200, 7) and rollout.mask.shape == rollout.logprobs.shape == (200, 5)
    responses, lengths = rollout.ids[:, 2:], rollout.mask.sum(1)
    assert torch.equal(rollout.mask, torch.arange(5) < lengths[:, None])
    assert (responses[~rollout.mask] == PAD).all() and (rollout.logprobs[~rollout.mask] == 0).all()
    last = responses[torch.arange(200), lengths - 1]
    assert (last[lengths < 5] == END).all()
    assert ((responses == END).sum(1) <= 1).all() and (last != END).any() and (lengths == 1).any()


def test_stored_logprobs_are_those_of_the_sampling_policy():
    policy = build_model(TINY, 5)
    rollout = sample_responses(policy, torch.full((8, 1), BOS), 6, gen(1))
    assert torch.allclose(rollout.logprobs, response_logprobs(policy, rollout.ids, rollout.mask), atol=1e-4)
    assert not rollout.logprobs.requires_grad


def test_sampled_frequencies_match_the_policy():
    probs = [0.0, 0.4, 0.1, 0.05, 0.05, 0.1, 0.3]
    rollout = sample_responses(FixedPolicy(probs), torch.full((20000, 1), BOS), 2, gen(0))
    counts = torch.bincount(rollout.ids[:, 1], minlength=V) / 20000
    assert torch.allclose(counts, torch.tensor(probs), atol=0.02)


def test_sampling_does_not_change_the_prompts():
    prompts = torch.full((4, 2), BOS)
    sample_responses(build_model(TINY, 0), prompts, 3, gen())
    assert torch.equal(prompts, torch.full((4, 2), BOS))


# ---------------------------------------------------------------- rewards, advantages
def test_penalised_rewards_by_hand():
    scores = torch.tensor([2.0, -1.0])
    logp = torch.tensor([[-1.0, -2.0, 0.0], [-0.5, -0.5, -0.5]])
    ref = torch.tensor([[-1.5, -1.0, 0.0], [-0.5, -1.5, -0.25]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]]).bool()
    expected = torch.tensor([[-0.05, 2.1, 0.0], [0.0, -0.1, -0.975]])
    assert torch.allclose(penalised_rewards(scores, logp, ref, mask, beta=0.1), expected, atol=1e-6)


def test_penalised_rewards_sum_to_the_regularised_objective_and_ignore_padding():
    mask = random_mask(16, 6)
    logp, ref, scores = (torch.randn(shape, generator=gen(i)) for i, shape in enumerate([(16, 6), (16, 6), (16,)]))
    rewards = penalised_rewards(scores, logp, ref, mask, beta=0.3)
    total = scores - 0.3 * ((logp - ref) * mask).sum(1)
    assert torch.allclose(rewards.sum(1), total, atol=1e-5) and (rewards[~mask] == 0).all()


def reference_gae(rewards, values, length, gamma, lam):
    """The double sum of the definition for one response."""
    v = [*values[:length], 0.0]
    delta = [rewards[t] + gamma * v[t + 1] - v[t] for t in range(length)]
    return [sum((gamma * lam) ** (k - t) * delta[k] for k in range(t, length)) for t in range(length)]


@pytest.mark.parametrize(("gamma", "lam"), [(1.0, 0.95), (0.9, 0.5), (1.0, 1.0), (0.7, 0.0), (0.0, 0.9)])
def test_gae_matches_the_definition(gamma, lam):
    mask = random_mask(12, 5, seed=2)
    rewards = torch.randn(12, 5, generator=gen(0), dtype=torch.float64) * mask
    values = torch.randn(12, 5, generator=gen(1), dtype=torch.float64) * mask
    advantages, returns = gae(rewards, values, mask, gamma, lam)
    for i, length in enumerate(mask.sum(1).tolist()):
        expected = reference_gae(rewards[i].tolist(), values[i].tolist(), length, gamma, lam)
        assert advantages[i, :length].tolist() == pytest.approx(expected, abs=1e-9)
        assert (advantages[i, length:] == 0).all() and (returns[i, length:] == 0).all()
    assert torch.allclose(returns, advantages + values)


def test_gae_ends_the_episode_at_the_last_token_whatever_the_padding_holds():
    rewards = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    values = torch.tensor([[0.5, 0.25, 100.0, -100.0]])
    mask = torch.tensor([[True, True, False, False]])
    advantages, returns = gae(rewards, values, mask, 1.0, 1.0)
    assert torch.allclose(advantages, torch.tensor([[0.5, 0.75, 0.0, 0.0]]))
    assert torch.allclose(returns, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))


def test_gae_does_not_change_its_inputs_and_checks_its_parameters():
    rewards, values, mask = torch.ones(2, 3), torch.ones(2, 3), torch.tensor([[1, 1, 0], [1, 0, 0]]).bool()
    gae(rewards, values, mask, 0.9, 0.9)
    assert torch.equal(rewards, torch.ones(2, 3)) and torch.equal(values, torch.ones(2, 3))
    for gamma, lam in ((1.1, 0.5), (-0.1, 0.5), (0.5, 1.5), (0.5, -0.1)):
        with pytest.raises(ValueError):
            gae(rewards, values, mask, gamma, lam)


def test_standardise_uses_only_the_masked_entries():
    mask = random_mask(6, 4)
    x = torch.where(mask, torch.randn(6, 4, generator=gen()), torch.tensor(1e6))
    out = standardise(x, mask)
    assert (out[~mask] == 0).all()
    assert out[mask].mean().item() == pytest.approx(0.0, abs=1e-5)
    assert out[mask].std().item() == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------- the clipped loss
def test_clipped_loss_table():
    """ratio, advantage -> the surrogate and whether the policy still gets a gradient."""
    table = [
        (1.5, 1.0, 1.2, False),  # already more likely than allowed: no reason to push further
        (0.5, 1.0, 0.5, True),  # a good token became less likely: must come back
        (1.5, -1.0, -1.5, True),  # a bad token became more likely: must come back
        (0.5, -1.0, -0.8, False),  # already less likely than allowed
        (1.1, 2.0, 2.2, True),  # inside the interval nothing is clipped
    ]
    for ratio, advantage, surrogate, has_gradient in table:
        logp = torch.tensor([[math.log(ratio)]], requires_grad=True)
        loss = clipped_policy_loss(
            logp, torch.zeros(1, 1), torch.tensor([[advantage]]), torch.ones(1, 1, dtype=torch.bool), 0.2
        )
        loss.backward()
        assert loss.item() == pytest.approx(-surrogate, abs=1e-5)
        assert (abs(logp.grad.item()) > 0) is has_gradient


def test_clipped_loss_starts_as_the_policy_gradient():
    mask = random_mask(8, 5)
    old = torch.randn(8, 5, generator=gen(0))
    logp = old.clone().requires_grad_()
    advantages = torch.randn(8, 5, generator=gen(1))
    clipped_policy_loss(logp, old, advantages, mask, 0.2).backward()
    assert torch.allclose(logp.grad, -advantages * mask / mask.sum(), atol=1e-6)


def test_clipped_loss_averages_tokens_and_ignores_padding():
    mask = random_mask(8, 5)
    logp, old, adv = (torch.randn(8, 5, generator=gen(i)) for i in range(3))
    loss = clipped_policy_loss(logp, old, adv, mask, 0.1).item()
    terms = []
    for i, t in mask.nonzero().tolist():
        rho, a = math.exp(logp[i, t] - old[i, t]), adv[i, t].item()
        terms.append(min(rho * a, min(max(rho, 0.9), 1.1) * a))
    assert loss == pytest.approx(-sum(terms) / len(terms), abs=1e-4)


def test_clipped_loss_sends_no_gradient_to_the_old_policy_or_the_advantages():
    logp, old, adv = (torch.randn(2, 3, generator=gen(i), requires_grad=True) for i in range(3))
    clipped_policy_loss(logp, old, adv, torch.ones(2, 3, dtype=torch.bool), 0.2).backward()
    assert old.grad is None and adv.grad is None and logp.grad is not None


@pytest.mark.parametrize("clip", [0.0, -0.2])
def test_clip_must_be_positive(clip):
    with pytest.raises(ValueError):
        clipped_policy_loss(torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1, 1), torch.ones(1, 1).bool(), clip)


def test_values_are_read_before_the_token_is_written():
    class Column(nn.Module):
        def forward(self, ids):
            return torch.arange(ids.shape[1]).float().expand(ids.shape)

    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]]).bool()
    values = response_values(Column(), torch.zeros(2, 7, dtype=torch.long), mask)  # prompt of 3 tokens
    assert values.tolist() == [[2.0, 3.0, 4.0, 0.0], [2.0, 0.0, 0.0, 0.0]]


# ---------------------------------------------------------------- the update and the loop
def reference_update(policy, value_model, rollout, rewards, optimizer, config):
    ids, mask = rollout.ids, rollout.mask
    n = mask.shape[1]
    with torch.no_grad():
        values = value_model(ids)[:, -n - 1 : -1] * mask
        rows = [
            reference_gae(rewards[i].tolist(), values[i].tolist(), length, config.gamma, config.lam)
            for i, length in enumerate(mask.sum(1).tolist())
        ]
        advantages = torch.tensor([row + [0.0] * (n - len(row)) for row in rows])
        returns = advantages + values
        inside = advantages[mask]
        advantages = (advantages - inside.mean()) / (inside.std() + 1e-8)
    fractions = []
    for _ in range(config.epochs):
        logp = policy(ids)[:, -n - 1 : -1].log_softmax(-1).gather(-1, ids[:, -n:, None])[..., 0]
        ratio = (logp - rollout.logprobs)[mask].exp()
        fractions.append(((ratio < 1 - config.clip) | (ratio > 1 + config.clip)).float().mean().item())
        a = advantages[mask]
        policy_loss = -torch.minimum(ratio * a, ratio.clamp(1 - config.clip, 1 + config.clip) * a).mean()
        value_loss = 0.5 * F.mse_loss(value_model(ids)[:, -n - 1 : -1][mask], returns[mask])
        optimizer.zero_grad()
        (policy_loss + value_loss).backward()
        for model in (policy, value_model):
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()
    return sum(fractions) / len(fractions)


@pytest.mark.parametrize(("max_grad_norm", "step"), [(0.5, 0.5), (1e9, 0.05)])
def test_update_matches_a_reference_implementation(max_grad_norm, step):
    config = PPOConfig(
        1, 5, beta=0.1, lr=5e-3, value_lr=5e-3, epochs=3, clip=0.1, gamma=0.9, lam=0.8, max_grad_norm=max_grad_norm
    )
    outcomes = []
    for update in (ppo_update, reference_update):
        policy, value_model = build_model(TINY, 0), ScalarHead(build_model(TINY, 1))
        rollout = sample_responses(policy, torch.full((16, 2), BOS), 5, gen(2))
        rewards = torch.randn(16, 5, generator=gen(3)) * rollout.mask
        optimizer = torch.optim.SGD([*policy.parameters(), *value_model.parameters()], lr=step)
        fraction = update(policy, value_model, rollout, rewards, optimizer, config)
        outcomes.append((fraction, {**params(policy), **{"v." + k: p for k, p in params(value_model).items()}}))
    assert outcomes[0][0] == pytest.approx(outcomes[1][0], abs=0.03) and outcomes[1][0] > 0
    for name, value in outcomes[1][1].items():
        assert torch.allclose(outcomes[0][1][name], value, atol=2e-3), name


def count_sixes(ids, mask):
    return ((ids == 6) & mask).sum(1).float()


def test_ppo_scores_the_whole_sequence():
    seen = []

    def score(ids, mask):
        seen.append((ids, mask))
        return torch.arange(len(ids)).float()

    policy, prompts = build_model(TINY, 0), torch.full((6, 2), BOS)
    first = sample_responses(policy, prompts, 4, gen(9))
    config = PPOConfig(iterations=2, max_new_tokens=4, beta=0.1, lr=1e-2, value_lr=1e-3, epochs=2, seed=9)
    history = train_ppo(policy, ScalarHead(build_model(TINY, 1)), score, prompts, config)
    assert len(history) == len(seen) == 2
    assert torch.equal(seen[0][0], first.ids)
    assert torch.equal(seen[0][1], torch.cat([torch.ones(6, 2, dtype=torch.bool), first.mask], dim=1))
    assert history[0].score == pytest.approx(2.5) and history[0].kl == pytest.approx(0.0, abs=1e-4)


def test_ppo_measures_the_kl_against_the_starting_policy():
    prompts = torch.full((16, 1), BOS)

    def run(iterations):
        policy = build_model(TINY, 0)
        config = PPOConfig(iterations, max_new_tokens=4, beta=0.0, lr=1e-2, value_lr=1e-3, seed=9)
        return policy, train_ppo(policy, ScalarHead(build_model(TINY, 1)), count_sixes, prompts, config)

    after_two, start = run(2)[0], build_model(TINY, 0)
    history = run(3)[1]
    generator = gen(9)
    for _ in range(2):  # advance the generator past the first two rollouts: 4 draws for 16 rows each
        sample_responses(start, prompts, 4, generator)
    third = sample_responses(after_two, prompts, 4, generator)
    expected = (third.logprobs - response_logprobs(start, third.ids, third.mask)).sum(1).mean().item()
    assert history[2].kl == pytest.approx(expected, abs=1e-3) and abs(expected) > 1e-2


def every_response(max_tokens):
    """All responses of at most max_tokens tokens over END and the letters 3 .. V - 1, after the prompt BOS."""
    rows, lengths = [], []
    for k in range(max_tokens + 1):
        for letters in itertools.product(range(3, V), repeat=k):
            body = [*letters, END][:max_tokens]
            rows.append([BOS, *body] + [PAD] * (max_tokens - len(body)))
            lengths.append(len(body))
    return torch.tensor(rows), torch.arange(max_tokens) < torch.tensor(lengths)[:, None]


class LettersOnly(nn.Module):
    """A GPT that cannot write PAD or BOS, so that every_response lists everything it can say."""

    def __init__(self, seed):
        super().__init__()
        self.gpt = build_model(TINY, seed)
        self.register_buffer("ban", torch.tensor([-1e4, 0, -1e4, 0, 0, 0, 0]))

    def forward(self, ids, segments=None):
        return self.gpt(ids) + self.ban


@pytest.mark.parametrize("beta", [1.0, 0.3])
def test_ppo_approaches_the_exact_optimum_of_the_penalised_objective(beta):
    policy = LettersOnly(0)
    ids, mask = every_response(3)
    log_ref = response_logprobs(policy, ids, mask).sum(1).detach()
    assert log_ref.exp().sum().item() == pytest.approx(1.0, abs=1e-4)
    scores = count_sixes(ids[:, 1:], mask)
    best = beta * torch.logsumexp(log_ref + scores / beta, 0).item()
    start = (log_ref.exp() * scores).sum().item()
    config = PPOConfig(iterations=60, max_new_tokens=3, beta=beta, lr=3e-3, value_lr=3e-3)
    train_ppo(policy, ScalarHead(build_model(TINY, 1)), count_sixes, torch.full((128, 1), BOS), config)
    log_pi = response_logprobs(policy, ids, mask).sum(1).detach()
    reached = (log_pi.exp() * (scores - beta * (log_pi - log_ref))).sum().item()
    assert reached <= best + 1e-3  # nothing beats the closed form
    assert reached - start > 0.75 * (best - start)


def test_a_stronger_penalty_keeps_the_policy_closer_to_the_reference():
    kls = []
    for beta in (0.05, 2.0):
        policy = build_model(TINY, 0)
        config = PPOConfig(iterations=25, max_new_tokens=4, beta=beta, lr=3e-3, value_lr=3e-3)
        history = train_ppo(policy, ScalarHead(build_model(TINY, 1)), count_sixes, torch.full((64, 1), BOS), config)
        kls.append(sum(h.kl for h in history[-5:]) / 5)
    assert kls[0] > 2 * kls[1]


def test_ppo_does_not_change_the_prompts_and_is_reproducible():
    prompts = torch.full((8, 1), BOS)
    keep = copy.deepcopy(prompts)
    runs = []
    for seed in (0, 0, 1):
        config = PPOConfig(iterations=3, max_new_tokens=3, beta=0.1, lr=1e-3, value_lr=1e-3, seed=seed)
        runs.append(train_ppo(build_model(TINY, 0), ScalarHead(build_model(TINY, 1)), count_sixes, prompts, config))
    assert torch.equal(prompts, keep)
    assert [h.score for h in runs[0]] == pytest.approx([h.score for h in runs[1]])
    assert [h.kl for h in runs[0]] != pytest.approx([h.kl for h in runs[2]], abs=1e-7)


def test_reward_is_read_where_the_mask_says_not_where_the_ids_say():
    """A real token may have the id PAD (a tokenizer whose pad is its end token), and padding may be on the left."""

    class Column(nn.Module):
        def forward(self, ids):
            return torch.arange(ids.shape[1]).float().expand(ids.shape)

    ids = torch.tensor([[3, 4, PAD, PAD], [PAD, PAD, 3, 4]])
    mask = torch.tensor([[1, 1, 1, 0], [0, 0, 1, 1]]).bool()
    assert reward_scores(Column(), ids, mask).tolist() == [2.0, 3.0]


def test_sampling_always_runs_every_round():
    probs = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # END at once
    generator, other = gen(0), gen(0)
    rollout = sample_responses(FixedPolicy(probs), torch.full((3, 2), BOS), 4, generator)
    assert rollout.ids.shape == (3, 6) and rollout.mask.tolist() == [[True, False, False, False]] * 3
    for _ in range(4):
        torch.multinomial(torch.tensor([probs] * 3), 1, generator=other)
    assert torch.equal(generator.get_state(), other.get_state())


def test_standardise_of_equal_entries_is_zero():
    mask = torch.tensor([[True, True, False]])
    assert torch.equal(standardise(torch.ones(1, 3), mask), torch.zeros(1, 3))


def test_clip_fraction_is_measured_on_the_ratio():
    ratios = torch.tensor([[1.21, 1.22, 0.81, 1.0]])  # clip 0.2: the first two are outside; on log-ratios only one is
    policy = FixedPolicy([0.0, 0.3, 0.1, 0.2, 0.2, 0.1, 0.1])
    ids, mask = torch.tensor([[BOS, 3, 4, 5, END]]), torch.ones(1, 4, dtype=torch.bool)
    now = response_logprobs(policy, ids, mask).detach()
    value_model = ScalarHead(build_model(TINY, 1))
    optimizer = torch.optim.SGD([*policy.parameters(), *value_model.parameters()], lr=0.0)
    config = PPOConfig(1, 4, beta=0.0, lr=0.0, value_lr=0.0, epochs=2)
    fraction = ppo_update(
        policy, value_model, Rollout(ids, mask, now - ratios.log()), torch.ones(1, 4), optimizer, config
    )
    assert fraction == pytest.approx(0.5)


def test_ppo_matches_a_reference_loop(monkeypatch):
    prompts = torch.full((16, 1), BOS)
    config = PPOConfig(3, 4, beta=0.5, lr=5e-3, value_lr=2e-3, epochs=2, clip=0.1, gamma=0.9, lam=0.8, seed=9)
    policy, value_model = build_model(TINY, 0), ScalarHead(build_model(TINY, 1))
    start = copy.deepcopy(policy)
    optimizer = torch.optim.AdamW(
        [{"params": policy.parameters(), "lr": 5e-3}, {"params": value_model.parameters(), "lr": 2e-3}],
        betas=BETAS,
        weight_decay=0.0,
    )
    generator, expected = gen(9), []
    for _ in range(3):
        rollout = sample_responses(policy, prompts, 4, generator)
        scores = count_sixes(rollout.ids[:, 1:], rollout.mask)
        log_ratio = rollout.logprobs - response_logprobs(start, rollout.ids, rollout.mask).detach()
        rewards = penalised_rewards(scores, log_ratio, torch.zeros_like(log_ratio), rollout.mask, 0.5)
        fraction = reference_update(policy, value_model, rollout, rewards, optimizer, config)
        expected.append((scores.mean().item(), log_ratio.sum(1).mean().item(), fraction))

    seen, original = [], torch.optim.AdamW.step

    def step(self, closure=None):
        seen.append((id(self), [(g["lr"], g["betas"], g["weight_decay"]) for g in self.param_groups]))
        return original(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    mine, my_values = build_model(TINY, 0), ScalarHead(build_model(TINY, 1))
    history = train_ppo(mine, my_values, count_sixes, prompts, config)
    for stats, (score, kl, fraction) in zip(history, expected, strict=True):
        assert stats.score == pytest.approx(score) and stats.kl == pytest.approx(kl, abs=1e-3)
        assert stats.clip_fraction == pytest.approx(fraction, abs=0.03)
    for ours, theirs in ((mine, policy), (my_values, value_model)):
        for p, q in zip(ours.parameters(), theirs.parameters(), strict=True):
            assert torch.allclose(p, q, atol=2e-3)
    assert len(seen) == 6 and len({optimizer_id for optimizer_id, _ in seen}) == 1
    assert all(sorted(groups) == [(2e-3, BETAS, 0.0), (5e-3, BETAS, 0.0)] for _, groups in seen)


def test_reward_training_uses_the_specified_optimizer(monkeypatch):
    seen, original = [], torch.optim.AdamW.step

    def step(self, closure=None):
        seen.append([(g["lr"], g["betas"], g["weight_decay"]) for g in self.param_groups])
        return original(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    config = RewardConfig(steps=2, batch_size=4, lr=2e-3)
    train_reward_model(ScalarHead(build_model(TINY, 0)), *preference_data(8, 0), config)
    assert seen == [[(2e-3, BETAS, 0.0)]] * 2
