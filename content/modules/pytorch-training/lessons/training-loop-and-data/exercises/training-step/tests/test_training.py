import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from training import (
    IGNORE_INDEX,
    Batch,
    EvalResult,
    StepResult,
    accumulation_step,
    evaluate,
    length_grouped_batches,
    make_loader,
    pad_collate,
    padding_fraction,
    token_loss_sum,
)

V = 13
PAD = 0


def sequences(n=12, seed=0, low=2, high=9):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(low, high, (n,), generator=g).tolist()
    return [torch.randint(1, V, (k,), generator=g).tolist() for k in lengths]


def make_model(seed=0, dropout=0.0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Embedding(V, 6), nn.Tanh(), nn.Dropout(dropout), nn.Linear(6, V)).double()


def flat_loss(model, seqs):
    """Mean next-token cross-entropy over every target token, computed one sequence at a time."""
    total, count = 0.0, 0
    for s in seqs:
        s = torch.tensor(s)
        logits = model(s[:-1])
        total = total + F.cross_entropy(logits, s[1:], reduction="sum")
        count += len(s) - 1
    return total / count, count


class TestPadCollate:
    def test_hand_example(self):
        batch = pad_collate([[5, 6, 7], [8, 9]], pad_id=PAD)
        assert isinstance(batch, Batch)
        assert batch.input_ids.tolist() == [[5, 6], [8, PAD]]
        assert batch.labels.tolist() == [[6, 7], [9, IGNORE_INDEX]]
        assert batch.attention_mask.tolist() == [[True, True], [True, False]]

    def test_dtypes_and_shapes(self):
        batch = pad_collate(sequences(), pad_id=PAD)
        width = max(len(s) for s in sequences()) - 1
        assert batch.input_ids.shape == batch.labels.shape == batch.attention_mask.shape == (12, width)
        assert batch.input_ids.dtype == torch.int64 and batch.labels.dtype == torch.int64
        assert batch.attention_mask.dtype == torch.bool

    def test_mask_and_labels_agree(self):
        batch = pad_collate(sequences(), pad_id=PAD)
        assert torch.equal(batch.attention_mask, batch.labels != IGNORE_INDEX)
        assert batch.attention_mask.sum().item() == sum(len(s) - 1 for s in sequences())

    def test_custom_ignore_index_and_tensor_input(self):
        batch = pad_collate([torch.tensor([1, 2, 3, 4]), torch.tensor([3, 3])], pad_id=7, ignore_index=-1)
        assert batch.input_ids.tolist() == [[1, 2, 3], [3, 7, 7]]
        assert batch.labels.tolist() == [[2, 3, 4], [3, -1, -1]]

    def test_mask_comes_from_lengths_not_from_pad_id(self):
        # token id 0 is a real token here and also the pad id
        batch = pad_collate([[0, 3, 0], [4, 0]], pad_id=0)
        assert batch.input_ids.tolist() == [[0, 3], [4, 0]]
        assert batch.labels.tolist() == [[3, 0], [0, IGNORE_INDEX]]
        assert batch.attention_mask.tolist() == [[True, True], [True, False]]

    def test_does_not_modify_inputs(self):
        seqs = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
        batch = pad_collate(seqs, pad_id=PAD)
        batch.input_ids[0, 0] = 99
        assert seqs[0].tolist() == [1, 2, 3]

    @pytest.mark.parametrize("bad", [[], [[1]], [[1, 2], []], [[[1, 2]]]])
    def test_rejects_bad_batches(self, bad):
        with pytest.raises(ValueError):
            pad_collate(bad, pad_id=PAD)


class TestTokenLossSum:
    def test_matches_masked_reference(self):
        batch = pad_collate(sequences(), pad_id=PAD)
        logits = torch.randn(*batch.labels.shape, V, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
        total, count = token_loss_sum(logits, batch.labels)
        mask = batch.attention_mask
        ref = -torch.log_softmax(logits, -1)[mask].gather(1, batch.labels[mask][:, None]).sum()
        assert count == int(mask.sum())
        torch.testing.assert_close(total, ref)

    def test_padding_logits_do_not_matter(self):
        batch = pad_collate([[1, 2, 3, 4], [5, 6]], pad_id=PAD)
        logits = torch.zeros(2, 3, V, dtype=torch.float64)
        a, _ = token_loss_sum(logits, batch.labels)
        logits[1, 1:] = 1e6
        b, _ = token_loss_sum(logits, batch.labels)
        assert a.item() == b.item() == pytest.approx(4 * math.log(V))

    def test_custom_ignore_index(self):
        batch = pad_collate([[1, 2, 3, 4], [5, 6]], pad_id=PAD, ignore_index=-1)
        logits = torch.randn(2, 3, V, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
        total, count = token_loss_sum(logits, batch.labels, ignore_index=-1)
        keep = batch.labels != -1
        assert count == 4
        torch.testing.assert_close(total, F.cross_entropy(logits[keep], batch.labels[keep], reduction="sum"))

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError):
            token_loss_sum(torch.zeros(2, 3, V), torch.zeros(2, 4, dtype=torch.int64))


class TestAccumulation:
    def _split(self, seqs, sizes):
        out, start = [], 0
        for k in sizes:
            out.append(pad_collate(seqs[start : start + k], pad_id=PAD))
            start += k
        return out

    def test_equals_one_full_batch_step_with_unequal_token_counts(self):
        seqs = sequences(12, seed=1)
        micro = self._split(seqs, [2, 7, 3])
        counts = [int(b.attention_mask.sum()) for b in micro]
        assert len(set(counts)) == 3
        a, b = make_model(), make_model()
        opt_a = torch.optim.SGD(a.parameters(), lr=0.5)
        opt_b = torch.optim.SGD(b.parameters(), lr=0.5)
        got = accumulation_step(a, opt_a, micro, max_grad_norm=1e9)
        ref = accumulation_step(b, opt_b, [pad_collate(seqs, pad_id=PAD)], max_grad_norm=1e9)
        assert got.n_tokens == ref.n_tokens == sum(len(s) - 1 for s in seqs)
        assert got.loss == pytest.approx(ref.loss, rel=1e-12)
        assert got.grad_norm == pytest.approx(ref.grad_norm, rel=1e-12)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(pa, pb, rtol=1e-12, atol=1e-14)

    def test_loss_and_gradient_match_an_independent_computation(self):
        seqs = sequences(9, seed=2)
        model, ref_model = make_model(), make_model()
        before = copy.deepcopy(ref_model.state_dict())
        got = accumulation_step(model, torch.optim.SGD(model.parameters(), lr=0.1), self._split(seqs, [4, 5]), 1e9)
        loss, count = flat_loss(ref_model, seqs)
        loss.backward()
        assert got.loss == pytest.approx(loss.item(), rel=1e-12)
        assert got.n_tokens == count
        norm = torch.sqrt(sum((p.grad**2).sum() for p in ref_model.parameters()))
        assert got.grad_norm == pytest.approx(norm.item(), rel=1e-12)
        for (name, p), g in zip(model.named_parameters(), [q.grad for q in ref_model.parameters()], strict=True):
            torch.testing.assert_close(p, before[name] - 0.1 * g, rtol=1e-12, atol=1e-14)

    def test_mean_of_micro_batch_means_would_be_wrong(self):
        seqs = sequences(12, seed=1)
        micro = self._split(seqs, [2, 7, 3])
        model = make_model()
        got = accumulation_step(model, torch.optim.SGD(model.parameters(), lr=0.0), micro, 1e9)
        naive = 0.0
        for b in micro:
            s, n = token_loss_sum(model(b.input_ids), b.labels)
            naive += s.item() / n / len(micro)
        assert abs(naive - got.loss) > 1e-3

    def test_clips_the_global_norm_before_the_step(self):
        seqs = sequences(8, seed=4)
        model, ref = make_model(), make_model()
        free = accumulation_step(ref, torch.optim.SGD(ref.parameters(), lr=0.0), self._split(seqs, [8]), 1e9)
        clipped = accumulation_step(model, torch.optim.SGD(model.parameters(), lr=0.0), self._split(seqs, [8]), 0.01)
        assert clipped.grad_norm == pytest.approx(free.grad_norm, rel=1e-12)
        norm = torch.sqrt(sum((p.grad**2).sum() for p in model.parameters()))
        assert norm.item() == pytest.approx(0.01, rel=1e-3)  # clip_grad_norm_ divides by norm + 1e-6

    def test_update_uses_the_clipped_gradient(self):
        seqs = sequences(8, seed=4)
        model = make_model()
        before = [p.detach().clone() for p in model.parameters()]
        accumulation_step(model, torch.optim.SGD(model.parameters(), lr=1.0), self._split(seqs, [4, 4]), 0.01)
        moved = torch.sqrt(sum(((p - b) ** 2).sum() for p, b in zip(model.parameters(), before, strict=True)))
        assert moved.item() == pytest.approx(0.01, rel=1e-3)

    def test_zeroes_stale_gradients(self):
        seqs = sequences(6, seed=5)
        model, ref = make_model(), make_model()
        for p in model.parameters():
            p.grad = torch.full_like(p, 100.0)
        a = accumulation_step(model, torch.optim.SGD(model.parameters(), lr=0.1), self._split(seqs, [3, 3]), 1e9)
        b = accumulation_step(ref, torch.optim.SGD(ref.parameters(), lr=0.1), self._split(seqs, [3, 3]), 1e9)
        assert a.grad_norm == pytest.approx(b.grad_norm, rel=1e-12)

    def test_adamw_two_steps_match_full_batch(self):
        seqs = sequences(10, seed=6)
        a, b = make_model(), make_model()
        oa = torch.optim.AdamW(a.parameters(), lr=0.01)
        ob = torch.optim.AdamW(b.parameters(), lr=0.01)
        for _ in range(2):
            accumulation_step(a, oa, self._split(seqs, [1, 4, 5]), 1.0)
            accumulation_step(b, ob, [pad_collate(seqs, pad_id=PAD)], 1.0)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(pa, pb, rtol=1e-10, atol=1e-12)

    def test_returns_step_result(self):
        model = make_model()
        got = accumulation_step(model, torch.optim.SGD(model.parameters(), lr=0.1), [pad_collate([[1, 2]], 0)], 1.0)
        assert isinstance(got, StepResult) and got.n_tokens == 1

    @pytest.mark.parametrize("case", ["empty", "no_tokens", "bad_norm"])
    def test_rejects_bad_input(self, case):
        model = make_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = pad_collate([[1, 2, 3]], 0)
        empty = Batch(batch.input_ids, torch.zeros_like(batch.attention_mask), torch.full_like(batch.labels, -100))
        args = {"empty": ([], 1.0), "no_tokens": ([empty], 1.0), "bad_norm": ([batch], 0.0)}[case]
        with pytest.raises(ValueError):
            accumulation_step(model, opt, *args)


class BoomError(Exception):
    pass


class Exploding(nn.Module):
    def forward(self, x):
        raise BoomError("boom")


class ModeProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = make_model()
        self.seen = []

    def forward(self, x):
        self.seen.append((torch.is_inference_mode_enabled(), self.training))
        return self.inner(x)


class TestEvaluate:
    def test_token_weighted_loss(self):
        seqs = sequences(10, seed=7)
        model = make_model(dropout=0.5)
        batches = [pad_collate(seqs[:3], PAD), pad_collate(seqs[3:], PAD)]
        got = evaluate(model, batches)
        model.eval()
        with torch.no_grad():
            loss, count = flat_loss(model, seqs)
        assert isinstance(got, EvalResult)
        assert got.n_tokens == count
        assert got.loss == pytest.approx(loss.item(), rel=1e-12)
        assert got.perplexity == pytest.approx(math.exp(loss.item()), rel=1e-12)

    def test_dropout_is_off_and_mode_restored(self):
        seqs = sequences(10, seed=8)
        model = make_model(dropout=0.5)
        model.train()
        batches = [pad_collate(seqs, PAD)]
        assert evaluate(model, batches).loss == evaluate(model, batches).loss
        assert model.training
        model.eval()
        evaluate(model, batches)
        assert not model.training

    def test_forward_runs_in_eval_mode_under_inference_mode(self):
        model = ModeProbe()
        model.train()
        evaluate(model, [pad_collate(sequences(4), PAD)])
        assert model.seen == [(True, False)]
        assert model.training

    def test_no_graph_and_no_gradients(self):
        model = make_model()
        evaluate(model, [pad_collate(sequences(4), PAD)])
        assert all(p.grad is None for p in model.parameters())

    def test_restores_mode_on_error(self):
        model = Exploding()
        model.train()
        with pytest.raises(BoomError):
            evaluate(model, [pad_collate([[1, 2]], PAD)])
        assert model.training

    def test_rejects_no_tokens(self):
        with pytest.raises(ValueError):
            evaluate(make_model(), [])


class TestLoader:
    def test_matches_a_seeded_reference_loader(self):
        seqs = sequences(10, seed=9)
        loader = make_loader(seqs, 4, seed=11, pad_id=PAD)
        ref = DataLoader(
            seqs,
            batch_size=4,
            shuffle=True,
            generator=torch.Generator().manual_seed(11),
            collate_fn=lambda b: pad_collate(b, PAD),
        )
        got = [b.input_ids for b in loader]
        want = [b.input_ids for b in ref]
        assert len(got) == 3
        for g, w in zip(got, want, strict=True):
            assert torch.equal(g, w)

    def test_same_seed_same_epochs_and_new_epoch_reshuffles(self):
        seqs = [[i, i + 1] for i in range(1, 11)]
        a = make_loader(seqs, 10, seed=1, pad_id=PAD)
        b = make_loader(seqs, 10, seed=1, pad_id=PAD)
        first_a, second_a = [next(iter(a)).input_ids[:, 0].tolist() for _ in range(2)]
        first_b = next(iter(b)).input_ids[:, 0].tolist()
        assert first_a == first_b
        assert first_a != second_a
        assert sorted(first_a) == list(range(1, 11))

    def test_order_does_not_depend_on_global_rng(self):
        seqs = [[i, i + 1] for i in range(1, 11)]
        torch.manual_seed(0)
        a = next(iter(make_loader(seqs, 10, seed=3, pad_id=PAD))).input_ids
        torch.manual_seed(1)
        b = next(iter(make_loader(seqs, 10, seed=3, pad_id=PAD))).input_ids
        assert torch.equal(a, b)

    def test_rejects_bad_batch_size(self):
        with pytest.raises(ValueError):
            make_loader([[1, 2]], 0, seed=0, pad_id=PAD)


class TestLengthGrouping:
    def test_procedure(self):
        lengths = [5, 1, 4, 1, 9, 3, 2]
        got = length_grouped_batches(lengths, 3, seed=2)
        chunks = [[1, 3, 6], [5, 2, 0], [4]]
        perm = torch.randperm(3, generator=torch.Generator().manual_seed(2)).tolist()
        assert got == [chunks[j] for j in perm]

    def test_ties_keep_index_order(self):
        lengths = [3, 1, 2, 2, 1, 3] * 20
        got = length_grouped_batches(lengths, 8, seed=4)
        order = [i for value in (1, 2, 3) for i in range(len(lengths)) if lengths[i] == value]
        chunks = [order[i : i + 8] for i in range(0, len(order), 8)]
        perm = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(4)).tolist()
        assert got == [chunks[j] for j in perm]

    def test_every_index_once(self):
        lengths = torch.randint(1, 100, (101,), generator=torch.Generator().manual_seed(0)).tolist()
        got = length_grouped_batches(lengths, 8, seed=0)
        assert sorted(i for b in got for i in b) == list(range(101))
        assert sorted(len(b) for b in got) == [5] + [8] * 12

    def test_reduces_padding(self):
        lengths = torch.randint(1, 200, (512,), generator=torch.Generator().manual_seed(1)).tolist()
        perm = torch.randperm(512, generator=torch.Generator().manual_seed(1)).tolist()
        random_batches = [perm[i : i + 16] for i in range(0, 512, 16)]
        grouped = length_grouped_batches(lengths, 16, seed=1)
        assert padding_fraction(lengths, random_batches) > 0.4
        assert padding_fraction(lengths, grouped) < 0.05

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            length_grouped_batches([1, 2], 0, seed=0)
        with pytest.raises(ValueError):
            length_grouped_batches([1, -2], 2, seed=0)


class TestPaddingFraction:
    def test_hand_example(self):
        # batch [0, 1]: lengths 2 and 4 -> 8 slots, 6 used; batch [2]: 3 slots, 3 used -> 1 - 9/11
        assert padding_fraction([2, 4, 3], [[0, 1], [2]]) == pytest.approx(2 / 11)

    def test_equal_lengths_have_no_padding(self):
        assert padding_fraction([5, 5, 5, 5], [[0, 1], [2, 3]]) == 0.0

    @pytest.mark.parametrize("batches", [[[]], [[0, 3]], [[-1]], []])
    def test_rejects_bad_batches(self, batches):
        with pytest.raises(ValueError):
            padding_fraction([1, 2, 3], batches)
