import copy
import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from model import ModelConfig, build_model
from preference import (
    BETAS,
    STD_EPS,
    DPOConfig,
    GRPOConfig,
    Pairs,
    dpo_loss,
    expected_dpo_loss,
    group_advantages,
    grpo_loss,
    per_token_kl,
    regularised_reward,
    sequence_logprobs,
    tilted_log_probs,
    train_dpo,
    train_grpo,
)
from rollout import END, PAD, fit_responses, response_logprobs, sample_responses
from torch import nn

torch.set_num_threads(1)
V = 8
TINY = ModelConfig(vocab_size=V, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=64)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def random_log_probs(*shape, seed=0):
    return torch.randn(*shape, generator=gen(seed), dtype=torch.float64).log_softmax(-1)


def random_mask(batch, n, seed=0):
    lengths = torch.randint(1, n + 1, (batch,), generator=gen(seed))
    lengths[0], lengths[1] = 1, n
    return torch.arange(n) < lengths[:, None]


# ---------------------------------------------------------------- the closed form
def test_tilted_distribution_by_hand():
    log_pi, log_z = tilted_log_probs(torch.tensor([0.5, 0.3, 0.2]).log(), torch.tensor([0.0, 1.0, 2.0]), beta=1.0)
    weights = [0.5, 0.3 * math.e, 0.2 * math.e**2]
    assert log_pi.exp().tolist() == pytest.approx([w / sum(weights) for w in weights], rel=1e-5)
    assert log_z.item() == pytest.approx(math.log(sum(weights)), rel=1e-5)


def test_tilted_distribution_is_normalised_per_prompt():
    log_ref, rewards = random_log_probs(4, 6), torch.randn(4, 6, generator=gen(1), dtype=torch.float64)
    log_pi, log_z = tilted_log_probs(log_ref, rewards, 0.3)
    assert log_pi.shape == (4, 6) and log_z.shape == (4,)
    assert torch.allclose(log_pi.exp().sum(-1), torch.ones(4, dtype=torch.float64))


def test_tilted_distribution_survives_a_tiny_beta():
    log_pi, log_z = tilted_log_probs(torch.tensor([0.9, 0.1]).log(), torch.tensor([1.0, 2.0]), beta=1e-3)
    assert torch.isfinite(log_z) and log_pi.exp().tolist() == pytest.approx([0.0, 1.0], abs=1e-6)


def test_tilting_limits_and_reward_offsets():
    log_ref, rewards = random_log_probs(5), torch.randn(5, generator=gen(1), dtype=torch.float64)
    assert torch.allclose(tilted_log_probs(log_ref, rewards, 1e6)[0], log_ref, atol=1e-4)
    base, log_z = tilted_log_probs(log_ref, rewards, 0.5)
    shifted, shifted_z = tilted_log_probs(log_ref, rewards + 3.0, 0.5)
    assert torch.allclose(base, shifted) and shifted_z.item() == pytest.approx(log_z.item() + 6.0)


def test_tilting_never_revives_an_impossible_response():
    log_ref = torch.tensor([0.5, 0.5, 0.0]).log()
    log_pi, _ = tilted_log_probs(log_ref, torch.tensor([0.0, 0.0, 100.0]), 0.1)
    assert log_pi.exp().tolist() == pytest.approx([0.5, 0.5, 0.0])


@pytest.mark.parametrize("beta", [0.0, -1.0])
def test_beta_must_be_positive(beta):
    with pytest.raises(ValueError):
        tilted_log_probs(torch.zeros(1), torch.zeros(1), beta)
    with pytest.raises(ValueError):
        dpo_loss(*[torch.zeros(1)] * 4, beta)


def test_regularised_reward_matches_its_definition():
    log_pi, log_ref = random_log_probs(3, 5), random_log_probs(3, 5, seed=1)
    rewards = torch.randn(3, 5, generator=gen(2), dtype=torch.float64)
    pi = log_pi.exp()
    kl = (pi * (log_pi - log_ref)).sum(-1)
    assert torch.allclose(regularised_reward(log_pi, log_ref, rewards, 0.7), (pi * rewards).sum(-1) - 0.7 * kl)


def test_regularised_reward_of_a_deterministic_policy_is_finite():
    log_pi = torch.tensor([1.0, 0.0]).log()
    value = regularised_reward(log_pi, torch.tensor([0.25, 0.75]).log(), torch.tensor([2.0, 5.0]), 0.5)
    assert value.item() == pytest.approx(2.0 - 0.5 * math.log(4), rel=1e-6)


@pytest.mark.parametrize("beta", [0.1, 0.5, 2.0])
def test_nothing_beats_the_closed_form(beta):
    log_ref, rewards = random_log_probs(6), torch.randn(6, generator=gen(1), dtype=torch.float64)
    log_pi, log_z = tilted_log_probs(log_ref, rewards, beta)
    best = regularised_reward(log_pi, log_ref, rewards, beta).item()
    assert best == pytest.approx(beta * log_z.item())
    for seed in range(200):
        other = (log_pi + 0.3 * torch.randn(6, generator=gen(seed), dtype=torch.float64)).log_softmax(-1)
        assert regularised_reward(other, log_ref, rewards, beta).item() <= best + 1e-12


# ---------------------------------------------------------------- the DPO loss
def test_dpo_loss_by_hand():
    chosen, rejected = torch.tensor([-1.0, -2.0]), torch.tensor([-3.0, -1.0])
    ref_chosen, ref_rejected = torch.tensor([-2.0, -2.0]), torch.tensor([-2.5, -3.0])
    margins = [(1.0 - -0.5) * 0.2, (0.0 - 2.0) * 0.2]
    expected = sum(math.log(1 + math.exp(-m)) for m in margins) / 2
    assert dpo_loss(chosen, rejected, ref_chosen, ref_rejected, 0.2).item() == pytest.approx(expected, rel=1e-5)


def test_dpo_loss_starts_at_log_two():
    logp, other = torch.randn(5, generator=gen(0)), torch.randn(5, generator=gen(1))
    assert dpo_loss(logp, other, logp, other, 0.1).item() == pytest.approx(math.log(2), rel=1e-6)


def test_dpo_gradient_is_weighted_by_the_probability_of_the_wrong_order():
    chosen, rejected, ref_chosen, ref_rejected = (
        torch.randn(6, generator=gen(i), requires_grad=True) for i in range(4)
    )
    dpo_loss(chosen, rejected, ref_chosen, ref_rejected, 0.5).backward()
    margin = 0.5 * ((chosen - ref_chosen) - (rejected - ref_rejected)).detach()
    weight = 0.5 * torch.sigmoid(-margin) / 6
    assert torch.allclose(chosen.grad, -weight, atol=1e-6) and torch.allclose(rejected.grad, weight, atol=1e-6)
    assert ref_chosen.grad is None and ref_rejected.grad is None


def test_dpo_loss_is_finite_for_huge_margins():
    big = torch.tensor([-4000.0])
    assert dpo_loss(big, torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.5).item() == pytest.approx(2000.0)


def test_dpo_loss_needs_four_tensors_of_one_shape():
    with pytest.raises(ValueError):
        dpo_loss(torch.zeros(3), torch.zeros(3), torch.zeros(3), torch.zeros(1), 0.1)


def test_expected_loss_matches_a_double_loop():
    logits, log_ref = torch.randn(5, generator=gen(0), dtype=torch.float64), random_log_probs(5, seed=1)
    preferred = torch.rand(5, 5, generator=gen(2), dtype=torch.float64)
    log_pi = logits.log_softmax(-1)
    total = 0.0
    for i, j in itertools.permutations(range(5), 2):
        one = dpo_loss(log_pi[i][None], log_pi[j][None], log_ref[i][None], log_ref[j][None], 0.4)
        total += preferred[i, j].item() * one.item()
    assert expected_dpo_loss(logits, log_ref, preferred, 0.4).item() == pytest.approx(total / 20)


def minimise(loss_fn, logits):
    logits = logits.clone().requires_grad_()
    optimizer = torch.optim.LBFGS([logits], max_iter=500, tolerance_grad=1e-10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(logits)
        loss.backward()
        return loss

    optimizer.step(closure)
    return logits.detach().log_softmax(-1)


@pytest.mark.parametrize("beta", [0.3, 1.0])
def test_dpo_and_exact_rl_reach_the_closed_form(beta):
    """Two optimisations that never see the formula, one from preferences and one from rewards, against the formula."""
    log_ref, rewards = random_log_probs(6), torch.randn(6, generator=gen(3), dtype=torch.float64)
    target = tilted_log_probs(log_ref, rewards, beta)[0].exp()
    preferred = torch.sigmoid(rewards[:, None] - rewards[None, :])  # Bradley-Terry
    start = torch.zeros(6, dtype=torch.float64)
    from_pairs = minimise(lambda z: expected_dpo_loss(z, log_ref, preferred, beta), start)
    from_rewards = minimise(lambda z: -regularised_reward(z.log_softmax(-1), log_ref, rewards, beta), start)
    assert torch.allclose(from_pairs.exp(), target, atol=1e-4)
    assert torch.allclose(from_rewards.exp(), target, atol=1e-4)


# ---------------------------------------------------------------- DPO on sequences
def test_sequence_logprobs_are_sums_over_the_response():
    policy, mask = build_model(TINY, 0), random_mask(4, 5)
    ids = torch.randint(0, V, (4, 7), generator=gen())
    got = sequence_logprobs(policy, ids, mask)
    log_p = policy(ids).log_softmax(-1)
    for i in range(4):
        expected = sum(log_p[i, 1 + t, ids[i, 2 + t]].item() for t in range(5) if mask[i, t])
        assert got[i].item() == pytest.approx(expected, abs=1e-4)


def make_pairs(n=24, seed=0):
    """The response with more sixes is preferred."""
    rollout = sample_responses(build_model(TINY, 7), torch.full((40 * n, 1), 2), 4, gen(seed))
    ids, mask = rollout.ids.view(-1, 2, 5), rollout.mask.view(-1, 2, 4)
    sixes = (ids == 6).sum(-1)
    keep = (sixes[:, 0] != sixes[:, 1]).nonzero().flatten()[:n]
    best = sixes[keep].argmax(1)
    return Pairs(ids[keep, best], mask[keep, best], ids[keep, 1 - best], mask[keep, 1 - best])


def test_dpo_training_matches_a_reference_loop():
    pairs, mine, other = make_pairs(), build_model(TINY, 1), build_model(TINY, 1)
    reference = copy.deepcopy(other)
    history = train_dpo(mine, pairs, DPOConfig(steps=4, batch_size=6, beta=0.3, lr=3e-3, max_grad_norm=0.5, seed=2))
    optimizer, generator = torch.optim.AdamW(other.parameters(), lr=3e-3, betas=BETAS, weight_decay=0.0), gen(2)
    assert len(history) == 4
    for stats in history:
        pick = torch.randint(0, 24, (6,), generator=generator)
        ratios = []
        for ids, mask in ((pairs.chosen_ids, pairs.chosen_mask), (pairs.rejected_ids, pairs.rejected_mask)):
            new, old = (response_logprobs(m, ids[pick], mask[pick]).sum(1) for m in (other, reference))
            ratios.append(new - old.detach())
        loss = F.softplus(-0.3 * (ratios[0] - ratios[1])).mean()
        assert stats.loss == pytest.approx(loss.item(), abs=1e-4)
        assert stats.chosen_logratio == pytest.approx(ratios[0].mean().item(), abs=1e-3)
        assert stats.rejected_logratio == pytest.approx(ratios[1].mean().item(), abs=1e-3)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(other.parameters(), 0.5)
        optimizer.step()
    for p, q in zip(mine.parameters(), other.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-3)


def test_dpo_training_separates_chosen_from_rejected():
    policy = build_model(TINY, 0)
    history = train_dpo(policy, make_pairs(100), DPOConfig(steps=120, batch_size=32, beta=0.5, lr=3e-3))
    assert history[0].loss == pytest.approx(math.log(2), abs=1e-5)
    assert history[-1].loss < 0.45
    assert history[-1].chosen_logratio - history[-1].rejected_logratio > 1.0


# ---------------------------------------------------------------- GRPO
def test_group_advantages_by_hand():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 2.0, 4.0, 6.0, 8.0])
    got = group_advantages(rewards, 4)
    std_a, std_b = 0.5, math.sqrt(20 / 3)
    expected = [0.75 / (std_a + STD_EPS)] + [-0.25 / (std_a + STD_EPS)] * 3
    expected += [x / (std_b + STD_EPS) for x in (-3.0, -1.0, 1.0, 3.0)]
    assert got.shape == (8,) and got.tolist() == pytest.approx(expected, rel=1e-5)


def test_equal_rewards_give_no_advantage():
    assert torch.equal(group_advantages(torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 3), torch.zeros(6))


def test_advantages_ignore_the_scale_and_offset_of_the_reward():
    rewards = torch.randn(12, generator=gen())
    assert torch.allclose(group_advantages(rewards, 4), group_advantages(10 * rewards + 5, 4), atol=2e-3)


@pytest.mark.parametrize(("n", "size"), [(6, 1), (6, 4), (6, 0)])
def test_group_size_must_fit(n, size):
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(n), size)


def test_group_advantages_do_not_change_the_rewards():
    rewards = torch.arange(6.0)
    group_advantages(rewards, 3)
    assert torch.equal(rewards, torch.arange(6.0))


def test_per_token_kl_is_never_negative_and_unbiased():
    log_pi, log_ref = random_log_probs(50), random_log_probs(50, seed=1)
    estimate = per_token_kl(log_pi, log_ref)
    assert (estimate >= 0).all() and torch.allclose(per_token_kl(log_pi, log_pi), torch.zeros(50, dtype=torch.float64))
    exact = (log_pi.exp() * (log_pi - log_ref)).sum()
    assert (log_pi.exp() * estimate).sum().item() == pytest.approx(exact.item(), rel=1e-9)
    assert per_token_kl(torch.tensor([0.0]), torch.tensor([-1.0])).item() == pytest.approx(math.exp(-1), rel=1e-6)


def test_per_token_kl_on_fixed_samples_has_the_gradient_of_the_reversed_kl():
    """The value is KL(pi || ref), but as a loss on samples of pi the term pulls along the gradient of KL(ref || pi)."""
    logits, log_ref = torch.randn(6, dtype=torch.float64, generator=gen(3)), random_log_probs(6, seed=1)
    logits.requires_grad_(True)
    log_pi = torch.log_softmax(logits, 0)
    (got,) = torch.autograd.grad((log_pi.exp().detach() * per_token_kl(log_pi, log_ref)).sum(), logits)
    log_pi = torch.log_softmax(logits, 0)
    (reversed_kl,) = torch.autograd.grad((log_ref.exp() * (log_ref - log_pi)).sum(), logits)
    log_pi = torch.log_softmax(logits, 0)
    (kl,) = torch.autograd.grad((log_pi.exp() * (log_pi - log_ref)).sum(), logits)
    assert torch.allclose(got, reversed_kl) and not torch.allclose(got, kl, atol=1e-2)


def test_grpo_loss_matches_a_token_by_token_reference():
    mask = random_mask(8, 5)
    logp, old, ref = (torch.randn(8, 5, generator=gen(i)) * 0.5 - 1 for i in range(3))
    advantages = torch.randn(8, generator=gen(3))
    got = grpo_loss(logp, old, ref, advantages, mask, clip=0.2, beta=0.3).item()
    means = []
    for i in range(8):
        terms = []
        for t in range(int(mask[i].sum())):
            rho, a, d = math.exp(logp[i, t] - old[i, t]), advantages[i].item(), (ref[i, t] - logp[i, t]).item()
            terms.append(-min(rho * a, min(max(rho, 0.8), 1.2) * a) + 0.3 * (math.exp(d) - d - 1))
        means.append(sum(terms) / len(terms))
    assert got == pytest.approx(sum(means) / 8, abs=1e-4)


def test_grpo_loss_starts_as_a_policy_gradient_with_equal_weight_per_response():
    mask = random_mask(6, 5)
    old = torch.randn(6, 5, generator=gen(0))
    logp, advantages = old.clone().requires_grad_(), torch.randn(6, generator=gen(1))
    grpo_loss(logp, old, old, advantages, mask, 0.2, 0.04).backward()
    expected = -(advantages / mask.sum(1) / 6)[:, None] * mask
    assert torch.allclose(logp.grad, expected, atol=1e-6)


def test_grpo_loss_reaches_only_the_current_policy():
    logp, old, ref = (torch.randn(2, 3, generator=gen(i), requires_grad=True) for i in range(3))
    advantages = torch.ones(2, requires_grad=True)
    grpo_loss(logp, old, ref, advantages, torch.ones(2, 3, dtype=torch.bool), 0.2, 0.1).backward()
    assert old.grad is None and ref.grad is None and advantages.grad is None and logp.grad is not None


@pytest.mark.parametrize(("clip", "beta"), [(0.0, 0.1), (0.2, -0.1)])
def test_grpo_loss_checks_its_parameters(clip, beta):
    x = torch.zeros(1, 1)
    with pytest.raises(ValueError):
        grpo_loss(x, x, x, torch.ones(1), torch.ones(1, 1, dtype=torch.bool), clip, beta)


PROMPTS = torch.arange(2, 8)[:, None]


def next_token(tokens, by=1):
    return (tokens - 2 + by) % 6 + 2


def names_the_next_token(ids, mask):
    return ((ids[:, 1] == next_token(ids[:, 0])) & (mask.sum(1) == 2)).float()


def supervised_start(seed):
    """A policy that answers x + 1, x + 2 or x + 3, each about one time in three, then stops."""
    asked = PROMPTS.repeat_interleave(3, 0)
    answers = next_token(asked, torch.tensor([1, 2, 3]).repeat(6)[:, None])
    policy = build_model(TINY, seed)
    demonstrations = torch.cat([asked, answers, torch.full_like(asked, END)], 1)
    fit_responses(policy, demonstrations, torch.ones(18, 2, dtype=torch.bool), steps=200, lr=3e-3)
    return policy


def test_grpo_training_matches_a_reference_loop():
    seen = []

    def reward(ids, mask):
        seen.append((ids.clone(), mask.clone()))
        return ((ids[:, 1:] == 6) & mask).sum(1).float()

    config = GRPOConfig(2, 4, max_new_tokens=3, beta=0.5, lr=5e-3, epochs=2, clip=0.1, max_grad_norm=0.5, seed=3)
    mine, other = build_model(TINY, 0), build_model(TINY, 0)
    reference = copy.deepcopy(other)
    history = train_grpo(mine, PROMPTS, reward, config)
    optimizer, generator = torch.optim.AdamW(other.parameters(), lr=5e-3, betas=BETAS, weight_decay=0.0), gen(3)
    for step, stats in enumerate(history):
        rollout = sample_responses(other, PROMPTS.repeat_interleave(4, 0), 3, generator)
        assert torch.equal(seen[step][0], rollout.ids) and torch.equal(seen[step][1], rollout.mask)
        rewards = ((rollout.ids[:, 1:] == 6) & rollout.mask).sum(1).float()
        groups = rewards.view(6, 4)
        assert stats.reward == pytest.approx(rewards.mean().item())
        assert stats.dead_groups == pytest.approx((groups.amax(1) == groups.amin(1)).float().mean().item())
        advantages = ((groups - groups.mean(1, True)) / (groups.std(1, keepdim=True) + 1e-4)).flatten()[:, None]
        ref = response_logprobs(reference, rollout.ids, rollout.mask).detach()
        for _ in range(2):
            logp = response_logprobs(other, rollout.ids, rollout.mask)
            rho = (logp - rollout.logprobs).exp()
            gain = torch.minimum(rho * advantages, rho.clamp(0.9, 1.1) * advantages)
            loss = -gain + 0.5 * ((ref - logp).exp() - (ref - logp) - 1)
            loss = ((loss * rollout.mask).sum(1) / rollout.mask.sum(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(other.parameters(), 0.5)
            optimizer.step()
    assert len(history) == 2
    for p, q in zip(mine.parameters(), other.parameters(), strict=True):
        assert torch.allclose(p, q, atol=2e-3)


def test_grpo_turns_a_checkable_reward_into_a_better_policy():
    policy = supervised_start(0)
    config = GRPOConfig(iterations=30, group_size=16, max_new_tokens=3, beta=0.0, lr=1e-3)
    history = train_grpo(policy, PROMPTS, names_the_next_token, config)
    assert history[0].reward < 0.6
    assert sum(h.reward for h in history[-5:]) / 5 > 0.8


def test_groups_with_equal_rewards_teach_nothing():
    policy = build_model(TINY, 0)
    before = copy.deepcopy(policy.state_dict())
    config = GRPOConfig(iterations=2, group_size=4, max_new_tokens=3, beta=0.0, lr=1e-2)
    history = train_grpo(policy, PROMPTS, lambda ids, mask: torch.ones(len(ids)), config)
    assert [h.dead_groups for h in history] == [1.0, 1.0] and [h.reward for h in history] == [1.0, 1.0]
    assert all(torch.allclose(before[k], v, atol=1e-7) for k, v in policy.state_dict().items())


def test_a_strong_kl_keeps_grpo_near_the_reference():
    start = supervised_start(0)
    distances = []
    for beta in (0.0, 5.0):
        policy = copy.deepcopy(start)
        train_grpo(policy, PROMPTS, names_the_next_token, GRPOConfig(20, 16, 3, beta, 1e-3))
        rollout = sample_responses(policy, PROMPTS.repeat(50, 1), 3, gen(1))
        ref = response_logprobs(start, rollout.ids, rollout.mask)
        distances.append((rollout.logprobs - ref).sum(1).mean().item())
    assert distances[1] < 0.75 * distances[0]


def test_training_does_not_change_its_data():
    pairs, prompts = make_pairs(8), PROMPTS.clone()
    keep = copy.deepcopy(pairs)
    train_dpo(build_model(TINY, 0), pairs, DPOConfig(steps=2, batch_size=4, beta=0.1, lr=1e-3))
    train_grpo(build_model(TINY, 0), prompts, names_the_next_token, GRPOConfig(1, 2, 3, 0.1, 1e-3))
    assert torch.equal(prompts, PROMPTS)
    for name in ("chosen_ids", "chosen_mask", "rejected_ids", "rejected_mask"):
        assert torch.equal(getattr(pairs, name), getattr(keep, name))
    assert (keep.chosen_ids[:, 1:][~keep.chosen_mask] == PAD).all()


def record_adamw(monkeypatch):
    """Every AdamW step from now on: which optimizer, and the settings of its groups."""
    seen, original = [], torch.optim.AdamW.step

    def step(self, closure=None):
        seen.append((id(self), [(g["lr"], g["betas"], g["weight_decay"]) for g in self.param_groups]))
        return original(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    return seen


def test_both_loops_use_one_optimizer_with_the_specified_settings(monkeypatch):
    pairs = make_pairs(8)
    seen = record_adamw(monkeypatch)
    train_dpo(build_model(TINY, 0), pairs, DPOConfig(steps=3, batch_size=4, beta=0.1, lr=2e-3))
    assert len(seen) == 3 and len({i for i, _ in seen}) == 1 and all(g == [(2e-3, BETAS, 0.0)] for _, g in seen)
    seen.clear()
    train_grpo(build_model(TINY, 0), PROMPTS, names_the_next_token, GRPOConfig(3, 2, 3, 0.1, 2e-3))
    assert len(seen) == 3 and len({i for i, _ in seen}) == 1 and all(g == [(2e-3, BETAS, 0.0)] for _, g in seen)


def test_dpo_applies_max_grad_norm():
    # gradients clipped far below Adam's eps = 1e-8 can move a weight by at most 0.1 lr
    policy, before = build_model(TINY, 0), build_model(TINY, 0)
    train_dpo(policy, make_pairs(8), DPOConfig(steps=1, batch_size=4, beta=0.5, lr=1e-2, max_grad_norm=1e-9))
    moved = max((p - q).abs().max().item() for p, q in zip(policy.parameters(), before.parameters(), strict=True))
    assert moved < 0.2 * 1e-2


def test_grpo_clip_must_not_be_negative():
    x = torch.zeros(1, 1)
    with pytest.raises(ValueError):
        grpo_loss(x, x, x, torch.ones(1), torch.ones(1, 1, dtype=torch.bool), -0.2, 0.1)
