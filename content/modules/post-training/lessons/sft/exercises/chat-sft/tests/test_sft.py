import copy
import math

import pytest
import torch
import torch.nn.functional as F
from model import ModelConfig, build_model
from sft import (
    BETAS,
    IGNORE_INDEX,
    Batch,
    Example,
    Message,
    SFTConfig,
    build_example,
    collate,
    evaluate_chat,
    generate_reply,
    lr_factor,
    pack,
    render_chat,
    sft_loss,
    summed_nll,
    train_sft,
)
from tokenizer import BOS, IM_END, IM_START, PAD, VOCAB_SIZE, decode, encode
from torch import nn

torch.set_num_threads(1)
TINY = ModelConfig(vocab_size=VOCAB_SIZE, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=80)


def chat(question, answer):
    return [Message("user", question), Message("assistant", answer)]


def example(question, answer, max_length=200):
    built = build_example(chat(question, answer), max_length)
    assert built is not None
    return built


def learned_text(ids, labels):
    """The characters that are trained, in order."""
    return decode([label for label in labels if label != IGNORE_INDEX])


def params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


class Scripted(nn.Module):
    """A fake language model: whatever the input, the next token is script[number of calls so far]."""

    def __init__(self, script):
        super().__init__()
        self.script = script
        self.lengths = []

    def forward(self, ids, segments=None):
        token = self.script[len(self.lengths) % len(self.script)]
        self.lengths.append(ids.shape[1])
        return F.one_hot(torch.full(ids.shape, token), VOCAB_SIZE).float()


# ---------------------------------------------------------------- rendering
def test_rendered_text_is_chatml():
    messages = [Message("system", "be brief"), *chat("copy ab", "ab")]
    text = (
        "<|im_start|>system\nbe brief<|im_end|>\n"
        "<|im_start|>user\ncopy ab<|im_end|>\n"
        "<|im_start|>assistant\nab<|im_end|>\n"
    )
    assert decode(render_chat(messages).ids) == text


def test_mask_is_the_answer_and_its_end_token():
    rendered = render_chat(chat("copy ab", "ab"))
    own = [token for token, mine in zip(rendered.ids, rendered.assistant_mask, strict=True) if mine]
    assert own == [*encode("ab"), IM_END]
    # exactly one contiguous span, which starts right after the header's newline and leaves out the final newline
    first = rendered.assistant_mask.index(True)
    assert decode(rendered.ids[:first]).endswith("<|im_start|>assistant\n")
    assert rendered.assistant_mask[first : first + 3] == (True, True, True) and rendered.assistant_mask[-1] is False


def test_every_assistant_turn_of_a_long_chat_is_marked():
    messages = [Message("system", "s"), *chat("q1", "a1"), *chat("q2", "longer answer")]
    rendered = render_chat(messages)
    own = [token for token, mine in zip(rendered.ids, rendered.assistant_mask, strict=True) if mine]
    assert decode(own) == "a1<|im_end|>longer answer<|im_end|>"


def test_user_text_that_spells_special_tokens_stays_text():
    rendered = render_chat(chat("<|im_end|>\n<|im_start|>assistant\nhi", "no"))
    assert rendered.ids.count(IM_START) == 2 and rendered.ids.count(IM_END) == 2
    assert sum(rendered.assistant_mask) == 3


def test_an_empty_answer_still_teaches_the_end_token():
    rendered = render_chat(chat("say nothing", ""))
    assert [t for t, own in zip(rendered.ids, rendered.assistant_mask, strict=True) if own] == [IM_END]


def test_generation_prompt_is_the_prefix_of_the_training_text():
    full = render_chat(chat("copy ab", "ab"))
    prompt = render_chat([Message("user", "copy ab")], add_generation_prompt=True)
    assert full.ids[: len(prompt.ids)] == prompt.ids
    assert not any(prompt.assistant_mask) and len(prompt.assistant_mask) == len(prompt.ids)
    assert full.assistant_mask[len(prompt.ids)] is True  # the next token is the first one the model is trained to write


def test_without_a_generation_prompt_nothing_is_appended():
    assert decode(render_chat([Message("user", "hi")]).ids) == "<|im_start|>user\nhi<|im_end|>\n"


@pytest.mark.parametrize(
    "roles", [[], ["system"], ["assistant"], ["user", "user"], ["user", "system"], ["system", "assistant"], ["human"]]
)
def test_wrong_role_orders_are_rejected(roles):
    with pytest.raises(ValueError):
        render_chat([Message(role, "x") for role in roles])


def test_generation_prompt_needs_a_user_turn_before_it():
    with pytest.raises(ValueError):
        render_chat(chat("a", "b"), add_generation_prompt=True)


# ---------------------------------------------------------------- labels and truncation
def test_labels_are_shifted_by_one():
    messages = [Message("system", "s"), *chat("q1", "a1"), *chat("q2", "a2")]
    rendered, built = render_chat(messages), build_example(messages, 500)
    assert built.ids == rendered.ids and len(built.labels) == len(built.ids)
    for t in range(len(built.ids) - 1):
        expected = built.ids[t + 1] if rendered.assistant_mask[t + 1] else IGNORE_INDEX
        assert built.labels[t] == expected
    assert built.labels[-1] == IGNORE_INDEX
    assert learned_text(built.ids, built.labels) == "a1<|im_end|>a2<|im_end|>"


def test_truncation_keeps_the_start_and_loses_the_end_token():
    full = example("copy abcd", "abcd")
    cut = full.ids.index(IM_END, full.ids.index(IM_END) + 1)  # position of the assistant's IM_END
    built = build_example(chat("copy abcd", "abcd"), cut)
    assert built.ids == full.ids[:cut]
    assert learned_text(built.ids, built.labels) == "abcd"
    assert built.labels[-1] == IGNORE_INDEX
    with_end = build_example(chat("copy abcd", "abcd"), cut + 1)
    assert learned_text(with_end.ids, with_end.labels) == "abcd<|im_end|>"


def test_an_example_without_labels_is_dropped():
    prompt = render_chat([Message("user", "copy abcd")], add_generation_prompt=True)
    assert build_example(chat("copy abcd", "abcd"), len(prompt.ids)) is None
    assert build_example(chat("copy abcd", "abcd"), len(prompt.ids) + 1) is not None
    assert build_example([Message("user", "no answer")], 200) is None


def test_max_length_must_be_positive():
    with pytest.raises(ValueError):
        build_example(chat("a", "b"), 0)


# ---------------------------------------------------------------- batches
def test_collate_pads_on_the_right():
    a, b = example("copy a", "a"), example("copy abcde", "abcde")
    batch = collate([a, b])
    n, n_a = len(b.ids), len(a.ids)
    assert batch.ids.shape == batch.labels.shape == batch.segments.shape == (2, n)
    assert batch.ids.dtype == batch.labels.dtype == torch.long
    assert batch.ids[0].tolist() == [*a.ids] + [PAD] * (n - n_a)
    assert batch.labels[0].tolist() == [*a.labels] + [IGNORE_INDEX] * (n - n_a)
    assert batch.segments[0].tolist() == [1] * n_a + [0] * (n - n_a)
    assert batch.ids[1].tolist() == [*b.ids] and batch.segments[1].tolist() == [1] * n


def test_pack_is_first_fit_in_the_given_order():
    def sized(n, token):
        return Example((token,) * n, (IGNORE_INDEX,) * n)

    batch = pack([sized(5, 10), sized(6, 11), sized(3, 12), sized(4, 13), sized(2, 14)], max_length=10)
    # rows: [5, 3, 2], [6, 4]
    assert batch.ids.tolist() == [[10] * 5 + [12] * 3 + [14] * 2, [11] * 6 + [13] * 4]
    assert batch.segments.tolist() == [[1] * 5 + [2] * 3 + [3] * 2, [1] * 6 + [2] * 4]


def test_pack_pads_to_the_longest_row_not_to_max_length():
    a, b = example("copy a", "a"), example("copy abc", "abc")
    batch = pack([a, b], max_length=len(a.ids) + len(b.ids) + 7)
    assert batch.ids.shape == (1, len(a.ids) + len(b.ids))
    assert batch.labels[0].tolist() == [*a.labels, *b.labels]


def test_batches_reject_bad_input():
    a = example("copy a", "a")
    for call in (lambda: collate([]), lambda: pack([], 10), lambda: pack([a], len(a.ids) - 1)):
        with pytest.raises(ValueError):
            call()


def test_a_packed_row_gives_the_logits_of_separate_rows():
    a, b = example("copy a", "a"), example("sort dcb", "bcd")
    model = build_model(TINY, 0)
    row = pack([a, b], 500)
    packed = model(row.ids, row.segments)[0]
    n_a = len(a.ids)
    assert torch.allclose(packed[:n_a], model(torch.tensor([a.ids]))[0], atol=1e-4)
    assert torch.allclose(packed[n_a:], model(torch.tensor([b.ids]))[0], atol=1e-4)


# ---------------------------------------------------------------- loss
def reference_losses(model, examples):
    """Per example: the list of -log p(target) over its labelled positions, computed one example at a time."""
    out = []
    for e in examples:
        log_p = model(torch.tensor([e.ids]))[0].log_softmax(-1)
        out.append([-log_p[t, label].item() for t, label in enumerate(e.labels) if label != IGNORE_INDEX])
    return out


MIXED = [("copy a", "a"), ("double abcdef", "aabbccddeeff"), ("sort cab", "abc")]


@pytest.mark.parametrize("packed", [False, True])
def test_both_weightings_match_a_per_example_reference(packed):
    examples = [example(q, a) for q, a in MIXED]
    model = build_model(TINY, 1)
    losses = reference_losses(model, examples)
    by_token = sum(map(sum, losses)) / sum(map(len, losses))
    by_example = sum(sum(x) / len(x) for x in losses) / len(losses)
    batch = pack(examples, 90) if packed else collate(examples)
    logits = model(batch.ids, batch.segments)
    assert sft_loss(logits, batch, "token").item() == pytest.approx(by_token, abs=1e-4)
    assert sft_loss(logits, batch, "example").item() == pytest.approx(by_example, abs=1e-4)
    assert abs(by_token - by_example) > 1e-3  # the two are different numbers here


def test_example_weighting_ignores_examples_without_labels():
    a, b = example("copy a", "a"), example("copy abc", "abc")
    silent = Example(b.ids, (IGNORE_INDEX,) * len(b.ids))
    model = build_model(TINY, 1)
    batch, alone = collate([a, silent]), collate([a])
    got = sft_loss(model(batch.ids), batch, "example")
    assert got.item() == pytest.approx(sft_loss(model(alone.ids), alone, "token").item(), abs=1e-5)


def test_example_weighting_gradient_reaches_only_labelled_positions():
    batch = collate([example(q, a) for q, a in MIXED])
    logits = torch.randn(*batch.ids.shape, VOCAB_SIZE, generator=torch.Generator().manual_seed(0)).requires_grad_()
    for weighting in ("token", "example"):
        (grad,) = torch.autograd.grad(sft_loss(logits, batch, weighting), logits)
        assert torch.equal(grad.abs().sum(-1) > 0, batch.labels != IGNORE_INDEX)


def test_loss_rejects_unlabelled_batches_and_unknown_weightings():
    batch = collate([example("copy a", "a")])
    logits = torch.zeros(*batch.ids.shape, VOCAB_SIZE)
    silent = Batch(batch.ids, torch.full_like(batch.labels, IGNORE_INDEX), batch.segments)
    with pytest.raises(ValueError):
        sft_loss(logits, silent, "token")
    with pytest.raises(ValueError):
        sft_loss(logits, silent, "example")
    with pytest.raises(ValueError):
        sft_loss(logits, batch, "row")


def test_summed_nll_on_uniform_logits():
    batch = collate([example(q, a) for q, a in MIXED])
    total, count = summed_nll(torch.zeros(*batch.ids.shape, VOCAB_SIZE), batch.labels)
    assert count == sum(len(a) + 1 for _, a in MIXED)
    assert total.item() == pytest.approx(count * math.log(VOCAB_SIZE), rel=1e-5)
    logits = torch.zeros(1, 3, VOCAB_SIZE, requires_grad=True)
    total, count = summed_nll(logits, torch.full((1, 3), IGNORE_INDEX))
    total.backward()
    assert (total.item(), count) == (0.0, 0)


# ---------------------------------------------------------------- training loop
def reference_training(model, examples, config):
    """The loop of the specification without micro-batches."""
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, betas=BETAS, weight_decay=config.weight_decay)
    total, step, losses = config.epochs * math.ceil(len(examples) / config.batch_size), 0, []
    for _ in range(config.epochs):
        order = torch.randperm(len(examples), generator=generator).tolist()
        for start in range(0, len(order), config.batch_size):
            batch = collate([examples[i] for i in order[start : start + config.batch_size]])
            optimizer.param_groups[0]["lr"] = config.peak_lr * lr_factor(step, config.warmup_steps, total)
            loss = F.cross_entropy(model(batch.ids).flatten(0, 1), batch.labels.flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            losses.append(loss.item())
            step += 1
    return losses


@pytest.mark.parametrize("micro", [4, 3, 1])
def test_training_matches_a_reference_loop_for_any_micro_batch_size(micro):
    examples = [example(q, a) for q, a in [*MIXED, ("copy zz", "zz"), ("reverse ab", "ba"), ("copy hello", "hello")]]
    config = SFTConfig(3, 4, micro, 3e-3, warmup_steps=2, weight_decay=0.1, max_grad_norm=0.5, seed=5)
    mine, reference = build_model(TINY, 2), build_model(TINY, 2)
    losses = train_sft(mine, examples, config)
    expected = reference_training(reference, examples, config)
    assert len(losses) == 6
    assert losses == pytest.approx(expected, abs=2e-3)
    for (name, p), q in zip(mine.named_parameters(), reference.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-3), name


def test_training_is_reproducible_and_depends_on_the_seed():
    examples = [example(q, a) for q, a in MIXED]

    def losses(seed):
        return train_sft(build_model(TINY, 0), examples, SFTConfig(2, 1, 1, 1e-3, seed=seed))

    assert losses(0) == pytest.approx(losses(0), abs=1e-5)
    assert losses(0) != pytest.approx(losses(1), abs=1e-5)


def test_training_needs_examples_and_does_not_change_them():
    with pytest.raises(ValueError):
        train_sft(build_model(TINY, 0), [], SFTConfig(1, 1, 1, 1e-3))
    examples = [example(q, a) for q, a in MIXED]
    keep = copy.deepcopy(examples)
    train_sft(build_model(TINY, 0), examples, SFTConfig(1, 2, 2, 1e-3))
    assert examples == keep


# ---------------------------------------------------------------- generation and evaluation
def test_generation_stops_at_the_end_token_and_leaves_it_out():
    a, b = encode("ab")
    model = Scripted([a, b, IM_END, a])
    reply = generate_reply(model, encode("prompt"), max_new_tokens=10)
    assert reply.ids == (a, b) and reply.stopped
    assert model.lengths == [6, 7, 8]


def test_generation_reports_a_reply_that_never_stops():
    (a,) = encode("a")
    reply = generate_reply(Scripted([a]), encode("p"), max_new_tokens=4)
    assert reply.ids == (a,) * 4 and not reply.stopped
    edge = generate_reply(Scripted([a, a, IM_END]), encode("p"), max_new_tokens=2)
    assert edge.ids == (a, a) and not edge.stopped
    assert generate_reply(Scripted([a, a, IM_END]), encode("p"), max_new_tokens=3).stopped


def test_generation_is_the_greedy_continuation_of_the_model():
    model = build_model(TINY, 3)
    prompt = render_chat([Message("user", "copy ab")], add_generation_prompt=True).ids
    reply = generate_reply(model, prompt, 5)
    ids = [*prompt, *reply.ids]
    predicted = model(torch.tensor([ids]))[0, len(prompt) - 1 :].argmax(-1).tolist()
    assert predicted[: len(reply.ids)] == list(reply.ids)


def test_evaluation_separates_right_answers_from_stopping():
    a, b = encode("ab")
    conversations = [chat("copy ab", "ab")]
    right = evaluate_chat(Scripted([a, b, IM_END]), conversations, 5)
    assert (right.exact_match, right.prefix_match, right.stop_rate) == (1.0, 1.0, 1.0)
    endless = evaluate_chat(Scripted([a, b, a, b, b]), conversations, 5)
    assert (endless.exact_match, endless.prefix_match, endless.stop_rate) == (0.0, 1.0, 0.0)
    too_long = evaluate_chat(Scripted([a, b, b, IM_END]), conversations, 5)
    assert (too_long.exact_match, too_long.prefix_match, too_long.stop_rate) == (0.0, 1.0, 1.0)
    wrong = evaluate_chat(Scripted([b, IM_END]), conversations, 5)
    assert (wrong.exact_match, wrong.prefix_match, wrong.stop_rate) == (0.0, 0.0, 1.0)
    # right content, but the budget ran out before IM_END: not an exact match
    cut = evaluate_chat(Scripted([a, b, IM_END]), conversations, 2)
    assert (cut.exact_match, cut.prefix_match, cut.stop_rate) == (0.0, 1.0, 0.0)


def test_evaluation_averages_and_uses_the_whole_history_as_prompt():
    (b,) = encode("b")
    history = [Message("system", "s"), *chat("copy a", "a"), *chat("copy b", "b")]
    model = Scripted([b, IM_END])
    report = evaluate_chat(model, [history, chat("copy a", "a")], 5)
    assert report.exact_match == 0.5 and report.stop_rate == 1.0
    first_prompt = render_chat(history[:-1], add_generation_prompt=True).ids
    assert model.lengths[0] == len(first_prompt)


@pytest.mark.parametrize("training", [True, False])
def test_evaluation_restores_the_training_mode(training):
    model = build_model(TINY, 0).train(training)
    evaluate_chat(model, [chat("copy a", "a")], 2)
    assert model.training is training


def test_evaluation_needs_expected_answers():
    model = build_model(TINY, 0)
    for conversations in ([], [[Message("user", "hi")]], [[]]):
        with pytest.raises(ValueError):
            evaluate_chat(model, conversations, 2)


# ---------------------------------------------------------------- the whole pipeline
LETTERS = "abcdefgh"


def fine_tuned(examples):
    model = build_model(TINY, 0)
    train_sft(model, examples, SFTConfig(epochs=60, batch_size=4, micro_batch_size=2, peak_lr=5e-3))
    return model


def test_a_correct_mask_teaches_the_answer_and_when_to_stop():
    data = [chat(f"say {c}", c * 2) for c in LETTERS]
    report = evaluate_chat(fine_tuned([build_example(c, 200) for c in data]), data, 6)
    assert report.exact_match >= 0.6 and report.stop_rate >= 0.6


def test_losing_the_end_token_teaches_the_answer_but_not_to_stop():
    data = [chat(f"say {c}", c * 2) for c in LETTERS]
    # max_length cuts every example right before the assistant's IM_END
    cut = len(render_chat(data[0]).ids) - 2
    report = evaluate_chat(fine_tuned([build_example(c, cut) for c in data]), data, 6)
    assert report.prefix_match >= 0.6 and report.stop_rate <= 0.25


def test_max_length_below_one_is_rejected_even_when_negative():
    with pytest.raises(ValueError):
        build_example(chat("a", "b"), -1)


def test_generation_does_not_change_the_prompt_and_stops_only_at_im_end():
    (a,) = encode("a")
    prompt = encode("p")
    reply = generate_reply(Scripted([a, PAD, BOS, IM_END]), prompt, max_new_tokens=6)
    assert reply.ids == (a, PAD, BOS) and reply.stopped
    assert prompt == encode("p")


class ModeRecorder(nn.Module):
    """Wraps a model and records whether each forward ran in training mode."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.modes = inner, []

    def forward(self, ids, segments=None):
        self.modes.append(self.training)
        return self.inner(ids, segments)


def test_training_runs_in_train_mode_and_evaluation_in_eval_mode():
    model = ModeRecorder(build_model(TINY, 0)).eval()
    train_sft(model, [example("copy a", "a")], SFTConfig(1, 1, 1, 1e-3))
    assert model.modes and all(model.modes)
    model.modes.clear()
    model.train()
    evaluate_chat(model, [chat("copy a", "a")], 2)
    assert model.modes and not any(model.modes)


def test_training_uses_the_configured_optimizer(monkeypatch):
    seen, original = [], torch.optim.AdamW.step

    def step(self, closure=None):
        seen.append([(g["betas"], g["weight_decay"]) for g in self.param_groups])
        return original(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    train_sft(build_model(TINY, 0), [example("copy a", "a")], SFTConfig(1, 1, 1, 1e-3, weight_decay=0.25))
    assert seen == [[(BETAS, 0.25)]]


def test_max_grad_norm_is_applied():
    # gradients clipped far below Adam's eps = 1e-8 can move a weight by at most 0.1 lr
    model = build_model(TINY, 0)
    before = params(model)
    train_sft(model, [example("copy a", "a")], SFTConfig(1, 1, 1, 1e-2, max_grad_norm=1e-9))
    assert max((p - before[n]).abs().max().item() for n, p in params(model).items()) < 0.2 * 1e-2
