import copy
import math
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from amp import (
    AmpStepResult,
    DynamicLossScaler,
    amp_step,
    batch_indices,
    checkpointed_sequential,
    load_checkpoint,
    save_checkpoint,
    saved_activation_bytes,
)
from torch import nn

# CPUs without native bf16 (e.g. aarch64 in the lab container) fall back to BLAS with a one-time UserWarning
pytestmark = pytest.mark.filterwarnings("ignore:mkldnn_matmul failed:UserWarning")

N, D_IN, D_OUT = 48, 10, 3


def data(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(N, D_IN, generator=g), torch.randint(0, D_OUT, (N,), generator=g)


def make_model(seed=0, dropout=0.0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(D_IN, 16), nn.GELU(), nn.Dropout(dropout), nn.Linear(16, D_OUT))


def make_blocks(seed=0, n=8, d=32, dropout=0.0):
    torch.manual_seed(seed)
    return nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout)) for _ in range(n)).double()


class TestScaler:
    def test_defaults_match_grad_scaler(self):
        ours = DynamicLossScaler().state_dict()
        theirs = torch.amp.GradScaler("cpu").state_dict()
        assert ours == theirs

    def test_hand_sequence(self):
        s = DynamicLossScaler(init_scale=8.0, growth_interval=2)
        history = []
        for found in [False, False, True, False, True, False, False, False]:
            s.update(found)
            history.append((s.scale, s.growth_tracker))
        assert history == [(8, 1), (16, 0), (8, 0), (8, 1), (4, 0), (4, 1), (8, 0), (8, 1)]

    def test_matches_grad_scaler_on_a_random_overflow_pattern(self):
        rng = random.Random(0)
        pattern = [rng.random() < 0.3 for _ in range(60)]
        ours = DynamicLossScaler(init_scale=1024.0, growth_interval=3)
        theirs = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=3)
        p = nn.Parameter(torch.zeros(4))
        opt = torch.optim.SGD([p], lr=0.0)
        for found in pattern:
            g = torch.full((4,), math.inf if found else 1.0)
            theirs.scale(torch.tensor(1.0))
            p.grad = g.clone()
            theirs.unscale_(opt)
            theirs.step(opt)
            theirs.update()
            p.grad = g.clone()
            assert ours.unscale_([p]) == found
            ours.update(found)
            assert ours.scale == theirs.get_scale()
            assert ours.growth_tracker == theirs.state_dict()["_growth_tracker"]

    def test_scale_and_unscale(self):
        s = DynamicLossScaler(init_scale=256.0)
        a = nn.Parameter(torch.tensor([1.0, 2.0]))
        b = nn.Parameter(torch.tensor(3.0))
        (s.scale_loss((a * a).sum())).backward()
        torch.testing.assert_close(a.grad, torch.tensor([512.0, 1024.0]))
        assert s.unscale_([a, b]) is False
        torch.testing.assert_close(a.grad, torch.tensor([2.0, 4.0]), rtol=0, atol=0)
        assert b.grad is None

    def test_scale_loss_returns_a_new_tensor(self):
        loss = torch.tensor(1.5)
        scaled = DynamicLossScaler(init_scale=4.0).scale_loss(loss)
        assert scaled.item() == 6.0 and loss.item() == 1.5

    def test_nan_counts_as_overflow(self):
        s = DynamicLossScaler()
        p = nn.Parameter(torch.zeros(3))
        p.grad = torch.tensor([0.0, float("nan"), 1.0])
        assert s.unscale_([p]) is True

    def test_state_dict_round_trip_and_grad_scaler_compat(self):
        s = DynamicLossScaler(init_scale=32.0, growth_interval=5)
        for found in [False, False, True, False]:
            s.update(found)
        t = DynamicLossScaler()
        t.load_state_dict(s.state_dict())
        assert t.state_dict() == s.state_dict()
        g = torch.amp.GradScaler("cpu")
        g.load_state_dict(s.state_dict())
        assert g.get_scale() == s.scale == 16.0

    def test_rejects_bad_settings_and_accepts_the_edges(self):
        for kwargs in [
            {"init_scale": 0.0},
            {"growth_factor": 1.0},
            {"backoff_factor": 1.0},
            {"backoff_factor": 0.0},
            {"growth_interval": 0},
        ]:
            with pytest.raises(ValueError):
                DynamicLossScaler(**kwargs)
        edge = DynamicLossScaler(init_scale=4.0, growth_factor=1.5, backoff_factor=0.25, growth_interval=1)
        edge.update(False)
        assert (edge.scale, edge.growth_tracker) == (6.0, 0)
        edge.update(True)
        assert (edge.scale, edge.growth_tracker) == (1.5, 0)

    def test_inf_in_any_parameter_is_found_and_all_are_unscaled(self):
        s = DynamicLossScaler(init_scale=2.0)
        a, b = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(2))
        a.grad = torch.tensor([2.0, 4.0])
        b.grad = torch.tensor([1.0, math.inf])
        assert s.unscale_([a, b]) is True
        torch.testing.assert_close(a.grad, torch.tensor([1.0, 2.0]), rtol=0, atol=0)


def torch_amp_step(model, opt, scaler, x, y, max_norm):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss.float()).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(opt)
    scaler.update()
    return loss.item()


class TestAmpStep:
    def test_matches_grad_scaler_training(self):
        x, y = data()
        a, b = make_model(), make_model()
        oa = torch.optim.AdamW(a.parameters(), lr=1e-2)
        ob = torch.optim.AdamW(b.parameters(), lr=1e-2)
        ours = DynamicLossScaler(init_scale=2.0**10, growth_interval=2)
        theirs = torch.amp.GradScaler("cpu", init_scale=2.0**10, growth_interval=2)
        for step in range(5):
            idx = batch_indices(N, 16, seed=0, step=step)
            got = amp_step(a, oa, ours, x[idx], y[idx], F.cross_entropy, 1.0)
            want = torch_amp_step(b, ob, theirs, x[idx], y[idx], 1.0)
            assert got.loss == want
            assert ours.scale == theirs.get_scale()
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(pa, pb)

    def test_forward_runs_in_bf16_and_master_weights_stay_fp32(self):
        x, y = data()
        model = make_model()
        dtypes = []
        model[0].register_forward_hook(lambda m, a, out: dtypes.append(out.dtype))
        amp_step(model, torch.optim.SGD(model.parameters(), lr=0.1), DynamicLossScaler(), x, y, F.cross_entropy, 1.0)
        assert dtypes == [torch.bfloat16]
        assert all(p.dtype == torch.float32 and p.grad.dtype == torch.float32 for p in model.parameters())

    def test_float16_autocast(self):
        x, y = data()
        model = make_model()
        dtypes = []
        model[0].register_forward_hook(lambda m, a, out: dtypes.append(out.dtype))
        got = amp_step(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            DynamicLossScaler(),
            x,
            y,
            F.cross_entropy,
            1.0,
            dtype=torch.float16,
        )
        assert dtypes == [torch.float16] and not got.skipped

    def test_without_autocast_equals_plain_fp32_step(self):
        x, y = data()
        a, b = make_model(), make_model()
        got = amp_step(
            a,
            torch.optim.SGD(a.parameters(), lr=0.1),
            DynamicLossScaler(init_scale=4.0),
            x,
            y,
            F.cross_entropy,
            1e9,
            dtype=None,
        )
        loss = F.cross_entropy(b(x), y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(b.parameters(), 1e9)
        torch.optim.SGD(b.parameters(), lr=0.1).step()
        assert got.loss == loss.item() and got.grad_norm == pytest.approx(norm.item(), rel=1e-6)
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(pa, pb)

    def test_overflow_skips_the_step_and_backs_off(self):
        x, y = data()
        model = make_model()
        before = copy.deepcopy(model.state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=0.1)
        scaler = DynamicLossScaler(init_scale=2.0**128)  # loss * 2**128 overflows float32
        got = amp_step(model, opt, scaler, x, y, F.cross_entropy, 1.0)
        assert isinstance(got, AmpStepResult)
        assert got.skipped and got.scale == 2.0**128 and math.isinf(got.grad_norm)
        assert math.isfinite(got.loss)
        assert scaler.scale == 2.0**127
        assert opt.state_dict()["state"] == {}
        for k, v in model.state_dict().items():
            assert torch.equal(v, before[k])
        after = amp_step(model, opt, scaler, x, y, F.cross_entropy, 1.0)
        assert not after.skipped

    def test_reported_grad_norm_is_unscaled(self):
        x, y = data()
        a, b = make_model(), make_model()
        ga = amp_step(
            a,
            torch.optim.SGD(a.parameters(), lr=0.0),
            DynamicLossScaler(init_scale=2.0**12),
            x,
            y,
            F.cross_entropy,
            1e9,
        )
        gb = amp_step(
            b, torch.optim.SGD(b.parameters(), lr=0.0), DynamicLossScaler(init_scale=1.0), x, y, F.cross_entropy, 1e9
        )
        assert ga.grad_norm == pytest.approx(gb.grad_norm, rel=1e-6)

    def test_rejects_bad_max_norm(self):
        model = make_model()
        x, y = data()
        with pytest.raises(ValueError):
            amp_step(
                model, torch.optim.SGD(model.parameters(), lr=0.1), DynamicLossScaler(), x, y, F.cross_entropy, 0.0
            )


class TestBatchIndices:
    def test_procedure(self):
        order0 = torch.randperm(10, generator=torch.Generator().manual_seed(7))
        order1 = torch.randperm(10, generator=torch.Generator().manual_seed(8))
        assert torch.equal(batch_indices(10, 3, seed=7, step=1), order0[3:6])
        assert torch.equal(batch_indices(10, 3, seed=7, step=3), order1[0:3])

    def test_each_epoch_is_a_permutation_without_the_remainder(self):
        got = torch.cat([batch_indices(10, 3, seed=1, step=s) for s in range(3)])
        assert len(set(got.tolist())) == 9

    def test_each_epoch_reshuffles_with_seed_plus_epoch(self):
        epochs = [torch.cat([batch_indices(12, 4, seed=3, step=3 * e + b) for b in range(3)]) for e in range(3)]
        for e, got in enumerate(epochs):
            assert torch.equal(got, torch.randperm(12, generator=torch.Generator().manual_seed(3 + e)))
        assert not torch.equal(epochs[0], epochs[1])

    @pytest.mark.parametrize(("n", "bs", "step"), [(10, 0, 0), (2, 3, 0), (10, 3, -1)])
    def test_rejects_bad_input(self, n, bs, step):
        with pytest.raises(ValueError):
            batch_indices(n, bs, seed=0, step=step)


class Trainer:
    """A small run that touches every piece of state: dropout (torch RNG), numpy and python RNG noise, AdamW,
    a warmup schedule, a loss scaler and the data order."""

    def __init__(self, seed):
        self.model = make_model(seed, dropout=0.3)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2, weight_decay=0.1)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / 4))
        self.scaler = DynamicLossScaler(init_scale=2.0**8, growth_interval=2)
        self.x, self.y = data()

    def step(self, step):
        idx = batch_indices(N, 16, seed=5, step=step)
        noise = float(np.random.rand()) + random.random()

        def loss_fn(out, y):
            return F.cross_entropy(out, y) + 1e-3 * noise

        result = amp_step(self.model, self.opt, self.scaler, self.x[idx], self.y[idx], loss_fn, 1.0)
        self.sched.step()
        return result.loss

    def save(self, path, step):
        save_checkpoint(path, model=self.model, optimizer=self.opt, scheduler=self.sched, scaler=self.scaler, step=step)

    def load(self, path):
        return load_checkpoint(path, model=self.model, optimizer=self.opt, scheduler=self.sched, scaler=self.scaler)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class TestResume:
    def test_resume_reproduces_the_run_bit_for_bit(self, tmp_path):
        seed_all(0)
        full = Trainer(seed=1)
        losses = [full.step(s) for s in range(6)]
        seed_all(0)
        first = Trainer(seed=1)
        head = [first.step(s) for s in range(3)]
        first.save(tmp_path / "ckpt.pt", step=3)
        seed_all(99)
        second = Trainer(seed=2)
        start = second.load(tmp_path / "ckpt.pt")
        tail = [second.step(s) for s in range(start, 6)]
        assert start == 3
        assert head + tail == losses
        for pa, pb in zip(full.model.parameters(), second.model.parameters(), strict=True):
            assert torch.equal(pa, pb)
        assert second.scaler.state_dict() == full.scaler.state_dict()
        assert second.sched.get_last_lr() == full.sched.get_last_lr()

    def test_model_only_resume_diverges(self, tmp_path):
        seed_all(0)
        full = Trainer(seed=1)
        losses = [full.step(s) for s in range(6)]
        seed_all(0)
        first = Trainer(seed=1)
        [first.step(s) for s in range(3)]
        first.save(tmp_path / "ckpt.pt", step=3)
        seed_all(99)
        second = Trainer(seed=2)
        state = torch.load(tmp_path / "ckpt.pt", weights_only=True)
        second.model.load_state_dict(state["model"])
        tail = [second.step(s) for s in range(3, 6)]
        assert tail != losses[3:]

    def test_file_layout(self, tmp_path):
        seed_all(0)
        t = Trainer(seed=1)
        t.step(0)
        np_state = np.random.get_state()
        t.save(tmp_path / "c.pt", step=1)
        payload = torch.load(tmp_path / "c.pt", weights_only=True)
        assert set(payload) == {"step", "model", "optimizer", "scheduler", "scaler", "rng"}
        assert payload["step"] == 1
        assert set(payload["rng"]) == {"torch", "python", "numpy"}
        assert torch.equal(payload["rng"]["torch"], torch.get_rng_state())
        assert payload["rng"]["python"] == random.getstate()
        name, keys, pos, has_gauss, cached = payload["rng"]["numpy"]
        assert (has_gauss, cached) == (np_state[3], np_state[4])
        assert name == "MT19937" and keys.dtype == torch.int64 and pos == np_state[2]
        assert np.array_equal(keys.numpy(), np_state[1])
        assert payload["scaler"] == t.scaler.state_dict()
        assert payload["optimizer"]["state"][0]["step"].item() == 1

    def test_atomic_write_leaves_no_temp_file_and_overwrites(self, tmp_path):
        seed_all(0)
        t = Trainer(seed=1)
        t.save(tmp_path / "c.pt", step=1)
        t.save(tmp_path / "c.pt", step=2)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["c.pt"]
        assert torch.load(tmp_path / "c.pt", weights_only=True)["step"] == 2

    def test_writes_path_dot_tmp_and_loads_with_weights_only(self, tmp_path, monkeypatch):
        seed_all(0)
        t = Trainer(seed=1)
        saved, loaded = [], []
        real_save, real_load = torch.save, torch.load

        def spy_save(obj, f, *args, **kwargs):
            saved.append(str(f))
            real_save(obj, f, *args, **kwargs)

        def spy_load(f, *args, **kwargs):
            loaded.append(kwargs.get("weights_only"))
            return real_load(f, *args, **kwargs)

        monkeypatch.setattr(torch, "save", spy_save)
        monkeypatch.setattr(torch, "load", spy_load)
        t.save(tmp_path / "c.pt", step=1)
        assert t.load(tmp_path / "c.pt") == 1
        assert saved == [str(tmp_path / "c.pt.tmp")]
        assert loaded == [True]

    def test_restores_the_rng_streams(self, tmp_path):
        seed_all(3)
        t = Trainer(seed=1)
        t.save(tmp_path / "c.pt", step=0)
        expected = (torch.rand(3), np.random.rand(3), random.random())
        seed_all(4)
        t.load(tmp_path / "c.pt")
        got = (torch.rand(3), np.random.rand(3), random.random())
        assert torch.equal(got[0], expected[0]) and np.array_equal(got[1], expected[1]) and got[2] == expected[2]

    def test_rejects_incomplete_file(self, tmp_path):
        torch.save({"step": 1}, tmp_path / "bad.pt")
        t = Trainer(seed=1)
        with pytest.raises(ValueError):
            t.load(tmp_path / "bad.pt")


class TestActivationCheckpointing:
    def _plain(self, blocks, x):
        h = x
        for b in blocks:
            h = b(h)
        return h

    def test_saved_bytes_plain_versus_checkpointed(self):
        blocks = make_blocks()
        x = torch.randn(4, 32, dtype=torch.float64, requires_grad=True)
        act = 4 * 32 * 8
        params = list(blocks.parameters())
        assert saved_activation_bytes(lambda: self._plain(blocks, x).sum(), params) == 16 * act
        for k in (1, 2, 4, 8):
            got = saved_activation_bytes(lambda k=k: checkpointed_sequential(blocks, x, k).sum(), params)
            assert got == k * act

    def test_saved_bytes_counts_a_shared_storage_once_and_skips_params(self):
        w = nn.Parameter(torch.randn(3, 3, dtype=torch.float64))
        x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        assert saved_activation_bytes(lambda: (x @ w).sum(), [w]) == 5 * 3 * 8
        assert saved_activation_bytes(lambda: (x * x).sum(), []) == 5 * 3 * 8
        assert saved_activation_bytes(lambda: (x @ w).sum(), []) == 5 * 3 * 8 + 9 * 8

    def test_saved_bytes_counts_whole_storages_of_views(self):
        x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        # x[1:] and x[:-1] are two different views of one 120-byte storage: counted once, in full
        assert saved_activation_bytes(lambda: (x[1:] * x[:-1]).sum(), []) == 5 * 3 * 8

    def test_parameters_get_gradients_when_the_input_needs_none(self):
        blocks = make_blocks(n=4)
        x = torch.randn(3, 32, dtype=torch.float64)  # e.g. embeddings computed under no_grad
        checkpointed_sequential(blocks, x, 2).sum().backward()
        assert all(p.grad is not None for p in blocks.parameters())

    def test_segments_split_like_array_split(self):
        blocks = make_blocks(n=7)
        x = torch.randn(2, 32, dtype=torch.float64, requires_grad=True)
        calls = []
        for i, b in enumerate(blocks):
            b.register_forward_pre_hook(lambda m, a, i=i: calls.append(i))
        params = list(blocks.parameters())
        assert saved_activation_bytes(lambda: checkpointed_sequential(blocks, x, 3).sum(), params) == 3 * 2 * 32 * 8
        calls.clear()
        out = checkpointed_sequential(blocks, x, 3)
        out.sum().backward()
        # forward runs blocks 0..6 once; backward recomputes the segments [5, 6], [3, 4], [0, 1, 2] in reverse order
        assert calls == [0, 1, 2, 3, 4, 5, 6, 5, 6, 3, 4, 0, 1, 2]

    def test_gradients_equal_plain_backward(self):
        blocks = make_blocks()
        x = torch.randn(4, 32, dtype=torch.float64, requires_grad=True)
        self._plain(blocks, x).pow(2).sum().backward()
        want = [p.grad.clone() for p in blocks.parameters()] + [x.grad.clone()]
        blocks.zero_grad()
        x.grad = None
        checkpointed_sequential(blocks, x, 3).pow(2).sum().backward()
        got = [p.grad for p in blocks.parameters()] + [x.grad]
        for g, w in zip(got, want, strict=True):
            torch.testing.assert_close(g, w, rtol=1e-12, atol=1e-14)

    def test_dropout_masks_are_replayed(self):
        blocks = make_blocks(dropout=0.5)
        x = torch.randn(4, 32, dtype=torch.float64, requires_grad=True)
        torch.manual_seed(5)
        plain = self._plain(blocks, x)
        plain.sum().backward()
        want = blocks[0][0].weight.grad.clone()
        blocks.zero_grad()
        torch.manual_seed(5)
        ck = checkpointed_sequential(blocks, x, 4)
        ck.sum().backward()
        assert torch.equal(ck, plain)
        torch.testing.assert_close(blocks[0][0].weight.grad, want, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("segments", [0, 9])
    def test_rejects_bad_segments(self, segments):
        with pytest.raises(ValueError):
            checkpointed_sequential(make_blocks(), torch.zeros(1, 32, dtype=torch.float64), segments)
