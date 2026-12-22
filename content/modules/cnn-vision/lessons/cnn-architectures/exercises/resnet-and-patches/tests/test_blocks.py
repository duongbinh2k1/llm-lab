import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from blocks import (
    ConvCost,
    PatchEmbedding,
    ResidualBlock,
    SmallResNet,
    accuracy,
    conv_cost,
    count_macs,
    fold_batchnorm,
    patchify,
    train_classifier,
)
from torch import nn


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    """Tiny tensors: threads only add overhead, and one thread keeps the training trajectory reproducible."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


PATTERNS = np.array(
    [
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]],  # plus
        [[1, 0, 1], [0, 1, 0], [1, 0, 1]],  # cross
        [[1, 1, 1], [0, 0, 0], [1, 1, 1]],  # two bars
    ],
    dtype=np.float64,
)


def make_task(n, size=10, seed=0, noise=0.3, dtype=torch.float32):
    """Images with one of three 3x3 patterns at a random position plus Gaussian noise; label = pattern index."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, n)
    x = noise * rng.standard_normal((n, 1, size, size))
    for i in range(n):
        r, c = rng.integers(0, size - 2, 2)
        x[i, 0, r : r + 3, c : c + 3] += PATTERNS[labels[i]]
    return torch.tensor(x, dtype=dtype), torch.tensor(labels)


def trained_bn(c, seed):
    """A BatchNorm2d with non-trivial affine parameters and running statistics, in eval mode."""
    torch.manual_seed(seed)
    bn = nn.BatchNorm2d(c).double()
    with torch.no_grad():
        bn.weight.uniform_(0.5, 2.0)
        bn.bias.normal_()
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.2, 3.0)
    return bn.eval()


def n_params(model):
    return sum(p.numel() for p in model.parameters())


class Probe(nn.Module):
    """Identity that records whether autograd is on and the module's mode at each call."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x):
        self.seen.append((torch.is_grad_enabled(), self.training))
        return x


class TestConvCost:
    def test_resnet_stem(self):
        assert conv_cost(3, 64, 7, 112, 112, bias=False) == ConvCost(params=9408, macs=118_013_952)

    def test_bias_adds_parameters_not_macs(self):
        a, b = conv_cost(64, 128, 3, 56, 56), conv_cost(64, 128, 3, 56, 56, bias=False)
        assert a.params == 73_856 and b.params == 73_728
        assert a.macs == b.macs == 231_211_008

    def test_clip_patch_embedding(self):
        assert conv_cost(3, 1024, 14, 16, 16, bias=False) == ConvCost(params=602_112, macs=154_140_672)

    def test_depthwise_separable_ratio(self):
        c, k = 256, 3
        std = conv_cost(c, c, k, 14, 14, bias=False)
        dw = conv_cost(c, c, k, 14, 14, groups=c, bias=False)
        pw = conv_cost(c, c, 1, 14, 14, bias=False)
        assert dw == ConvCost(params=2304, macs=451_584)
        assert (dw.macs + pw.macs) / std.macs == pytest.approx(1 / c + 1 / k**2)

    def test_matches_torch_parameter_count(self):
        conv = nn.Conv2d(12, 18, 5, groups=3)
        assert conv_cost(12, 18, 5, 1, 1, groups=3).params == n_params(conv)

    @pytest.mark.parametrize(
        "args", [(0, 4, 3, 1, 1, 1), (4, 4, 0, 1, 1, 1), (4, 4, 3, 0, 1, 1), (4, 6, 3, 1, 1, 4), (6, 4, 3, 1, 1, 4)]
    )
    def test_invalid(self, args):
        with pytest.raises(ValueError):
            conv_cost(*args)


class TestCountMacs:
    def test_single_conv_counts_batch(self):
        conv = nn.Conv2d(3, 8, 3, stride=2, padding=1)
        assert count_macs(conv, torch.zeros(4, 3, 16, 16)) == 4 * conv_cost(3, 8, 3, 8, 8).macs

    def test_grouped_conv_and_linear(self):
        model = nn.Sequential(nn.Conv2d(8, 8, 3, groups=8), nn.Flatten(), nn.Linear(8 * 4 * 4, 5))
        assert count_macs(model, torch.zeros(2, 8, 6, 6)) == 2 * (16 * 8 * 9 + 128 * 5)

    def test_lenet(self):
        lenet = nn.Sequential(
            nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2), nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Flatten(), nn.Linear(400, 120), nn.Tanh(), nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, 10),
        )  # fmt: skip
        assert count_macs(lenet, torch.zeros(1, 1, 32, 32)) == 416_520
        assert n_params(lenet) == 61_706

    def test_small_resnet_matches_layer_sum(self):
        model = SmallResNet(3, 10, width=8)
        expected = (
            conv_cost(3, 8, 3, 16, 16).macs
            + 2 * conv_cost(8, 8, 3, 16, 16).macs
            + conv_cost(8, 16, 3, 8, 8).macs
            + conv_cost(16, 16, 3, 8, 8).macs
            + conv_cost(8, 16, 1, 8, 8).macs
            + 16 * 10
        )
        assert count_macs(model, torch.zeros(1, 3, 16, 16)) == expected

    def test_hooks_removed_and_mode_kept(self):
        model = SmallResNet(1, 3, width=4)
        model.eval()
        count_macs(model, torch.zeros(2, 1, 8, 8))
        assert all(len(m._forward_hooks) == 0 for m in model.modules())
        assert not model.training

    def test_hooks_removed_when_forward_raises(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Linear(5, 2))
        with pytest.raises(RuntimeError, match="shape|size|mat"):
            count_macs(model, torch.zeros(1, 3, 8, 8))
        assert all(len(m._forward_hooks) == 0 for m in model.modules())

    def test_no_autograd_graph(self):
        model = nn.Linear(4, 3)
        x = torch.zeros(2, 4)
        assert count_macs(model, x) == 24
        assert model.weight.grad is None

    def test_no_grad_and_train_mode_kept(self):
        probe = Probe()
        model = nn.Sequential(nn.Linear(4, 3), probe).train()
        assert count_macs(model, torch.zeros(2, 4)) == 24
        assert probe.seen == [(False, True)] and model.training

    def test_linear_on_sequence_counts_every_position(self):
        assert count_macs(nn.Linear(4, 3), torch.zeros(2, 5, 4)) == 2 * 5 * 3 * 4


class TestResidualBlock:
    def test_identity_block_structure(self):
        block = ResidualBlock(8, 8)
        assert [name for name, _ in block.named_children()] == ["conv1", "bn1", "conv2", "bn2", "shortcut"]
        assert isinstance(block.shortcut, nn.Identity)
        assert block.conv1.bias is None and block.conv2.bias is None
        assert block.conv1.kernel_size == (3, 3) and block.conv1.padding == (1, 1)
        assert n_params(block) == 2 * 8 * 8 * 9 + 4 * 8

    def test_projection_block_structure(self):
        block = ResidualBlock(8, 16, stride=2)
        assert block.conv1.stride == (2, 2) and block.conv2.stride == (1, 1)
        assert isinstance(block.shortcut, nn.Sequential) and len(block.shortcut) == 2
        proj, bn = block.shortcut
        assert isinstance(proj, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)
        assert proj.kernel_size == (1, 1) and proj.stride == (2, 2) and proj.bias is None
        assert n_params(block) == 8 * 16 * 9 + 16 * 16 * 9 + 8 * 16 + 3 * 2 * 16

    def test_stride_without_channel_change_projects(self):
        assert isinstance(ResidualBlock(8, 8, stride=2).shortcut, nn.Sequential)

    @pytest.mark.parametrize(("c_in", "c_out", "stride"), [(4, 4, 1), (4, 8, 2), (4, 6, 1)])
    def test_forward_matches_reference(self, c_in, c_out, stride):
        torch.manual_seed(0)
        block = ResidualBlock(c_in, c_out, stride).double()
        x = torch.randn(3, c_in, 9, 9, dtype=torch.float64)
        for mode in (True, False):
            block.train(mode)
            ref_block = copy.deepcopy(block)
            h = F.relu(ref_block.bn1(F.conv2d(x, ref_block.conv1.weight, stride=stride, padding=1)))
            main = ref_block.bn2(F.conv2d(h, ref_block.conv2.weight, padding=1))
            if isinstance(ref_block.shortcut, nn.Identity):
                short = x
            else:
                short = ref_block.shortcut[1](F.conv2d(x, ref_block.shortcut[0].weight, stride=stride))
            torch.testing.assert_close(block(x), F.relu(main + short))

    def test_zero_gamma_makes_identity_block_a_relu(self):
        block = ResidualBlock(4, 4).double().eval()
        nn.init.zeros_(block.bn2.weight)
        x = torch.randn(2, 4, 6, 6, dtype=torch.float64)
        torch.testing.assert_close(block(x), F.relu(x))

    def test_output_shape(self):
        assert ResidualBlock(4, 8, 2)(torch.zeros(2, 4, 9, 9)).shape == (2, 8, 5, 5)

    def test_invalid(self):
        with pytest.raises(ValueError):
            ResidualBlock(0, 4)
        with pytest.raises(ValueError):
            ResidualBlock(4, 4, 0)


class TestSmallResNet:
    def test_structure_and_parameter_count(self):
        model = SmallResNet(3, 10, width=8)
        assert [name for name, _ in model.named_children()] == ["stem", "layer1", "layer2", "pool", "head"]
        stem = 3 * 8 * 9 + 2 * 8
        layer1 = 2 * 8 * 8 * 9 + 4 * 8
        layer2 = 8 * 16 * 9 + 16 * 16 * 9 + 8 * 16 + 6 * 16
        assert n_params(model) == stem + layer1 + layer2 + 16 * 10 + 10

    def test_forward_matches_composition(self):
        torch.manual_seed(1)
        model = SmallResNet(2, 5, width=4).double().eval()
        x = torch.randn(3, 2, 8, 10, dtype=torch.float64)
        h = model.layer2(model.layer1(model.stem(x)))
        torch.testing.assert_close(model(x), model.head(h.mean(dim=(2, 3))))
        assert model(x).shape == (3, 5)

    def test_invalid(self):
        with pytest.raises(ValueError):
            SmallResNet(1, 0)


class TestFoldBatchnorm:
    @pytest.mark.parametrize(
        ("kwargs", "bias"),
        [({"padding": 1}, True), ({"stride": 2}, False), ({"padding": 2, "dilation": 2, "groups": 2}, True)],
    )
    def test_matches_conv_then_bn_in_eval(self, kwargs, bias):
        torch.manual_seed(2)
        conv = nn.Conv2d(4, 6, 3, bias=bias, **kwargs).double()
        bn = trained_bn(6, 3)
        fused = fold_batchnorm(conv, bn)
        x = torch.randn(2, 4, 9, 9, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(fused(x), bn(conv(x)))
        assert isinstance(fused, nn.Conv2d) and fused.bias is not None
        assert (fused.stride, fused.padding, fused.dilation, fused.groups) == (
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        assert fused.weight.dtype == torch.float64

    def test_exact_formula(self):
        conv = nn.Conv2d(1, 2, 1, bias=True).double()
        with torch.no_grad():
            conv.weight.copy_(torch.tensor([[[[2.0]]], [[[-1.0]]]]))
            conv.bias.copy_(torch.tensor([1.0, 0.5]))
        bn = nn.BatchNorm2d(2, eps=0.0).double().eval()
        with torch.no_grad():
            bn.weight.copy_(torch.tensor([3.0, 1.0]))
            bn.bias.copy_(torch.tensor([0.0, 2.0]))
            bn.running_mean.copy_(torch.tensor([1.0, -0.5]))
            bn.running_var.copy_(torch.tensor([4.0, 0.25]))
        fused = fold_batchnorm(conv, bn)
        assert fused.weight.flatten().tolist() == [3.0, -2.0]
        assert fused.bias.tolist() == [0.0, 4.0]

    def test_inputs_not_modified(self):
        conv = nn.Conv2d(3, 4, 3).double()
        bn = trained_bn(4, 5)
        before = {k: v.clone() for k, v in {**conv.state_dict(), **bn.state_dict()}.items()}
        fused = fold_batchnorm(conv, bn)
        after = {**conv.state_dict(), **bn.state_dict()}
        assert all(torch.equal(before[k], after[k]) for k in before)
        assert fused.weight.data_ptr() != conv.weight.data_ptr()

    def test_folds_a_residual_block_branch(self):
        torch.manual_seed(6)
        block = ResidualBlock(4, 4).double()
        for _ in range(3):
            block(torch.randn(8, 4, 6, 6, dtype=torch.float64))
        block.eval()
        c1, c2 = fold_batchnorm(block.conv1, block.bn1), fold_batchnorm(block.conv2, block.bn2)
        x = torch.randn(2, 4, 6, 6, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(F.relu(c2(F.relu(c1(x))) + x), block(x))

    def test_invalid(self):
        conv = nn.Conv2d(3, 4, 3)
        with pytest.raises(ValueError):
            fold_batchnorm(conv, nn.BatchNorm2d(5))
        with pytest.raises(ValueError):
            fold_batchnorm(conv, nn.BatchNorm2d(4, affine=False))
        with pytest.raises(ValueError):
            fold_batchnorm(conv, nn.BatchNorm2d(4, track_running_stats=False))


class TestPatchify:
    def test_exact_order(self):
        x = torch.arange(2 * 4 * 4, dtype=torch.float64).reshape(1, 2, 4, 4)
        p = patchify(x, 2)
        assert p.shape == (1, 4, 8)
        assert p[0, 0].tolist() == [0, 1, 4, 5, 16, 17, 20, 21]
        assert p[0, 1].tolist() == [2, 3, 6, 7, 18, 19, 22, 23]
        assert p[0, 2].tolist() == [8, 9, 12, 13, 24, 25, 28, 29]

    def test_matches_unfold(self):
        x = torch.randn(3, 3, 12, 8, dtype=torch.float64)
        torch.testing.assert_close(patchify(x, 4), F.unfold(x, 4, stride=4).transpose(1, 2))

    def test_strided_conv_equals_patch_matmul(self):
        torch.manual_seed(7)
        w = torch.randn(5, 3, 4, 4, dtype=torch.float64)
        x = torch.randn(2, 3, 8, 12, dtype=torch.float64)
        conv = F.conv2d(x, w, stride=4).flatten(2).transpose(1, 2)
        torch.testing.assert_close(patchify(x, 4) @ w.reshape(5, -1).T, conv)

    def test_returns_new_tensor(self):
        x = torch.zeros(1, 1, 2, 2)
        p = patchify(x, 1)
        p += 1
        assert torch.all(x == 0)

    def test_invalid(self):
        with pytest.raises(ValueError):
            patchify(torch.zeros(1, 3, 10, 10), 4)
        with pytest.raises(ValueError):
            patchify(torch.zeros(1, 3, 8, 6), 4)
        with pytest.raises(ValueError):
            patchify(torch.zeros(3, 8, 8), 4)
        with pytest.raises(ValueError):
            patchify(torch.zeros(1, 3, 8, 8), 0)


class TestPatchEmbedding:
    def test_clip_vit_l14_embedding_size(self):
        emb = PatchEmbedding(224, 14, 3, 1024)
        assert emb.num_patches == 256
        assert {n: tuple(p.shape) for n, p in emb.named_parameters()} == {
            "proj.weight": (1024, 3, 14, 14),
            "cls": (1024,),
            "pos": (257, 1024),
        }
        assert n_params(emb) == 866_304

    def test_forward_matches_manual(self):
        torch.manual_seed(8)
        emb = PatchEmbedding(8, 4, 3, 6).double()
        x = torch.randn(2, 3, 8, 8, dtype=torch.float64)
        out = emb(x)
        assert out.shape == (2, 5, 6)
        patches = patchify(x, 4) @ emb.proj.weight.reshape(6, -1).T
        expected = torch.cat([emb.cls.expand(2, 1, 6), patches], dim=1) + emb.pos
        torch.testing.assert_close(out, expected)
        assert emb.proj.bias is None and emb.proj.stride == (4, 4)

    def test_construction_order_and_init_scale(self):
        torch.manual_seed(9)
        emb = PatchEmbedding(32, 4, 3, 64)
        torch.manual_seed(9)
        proj = nn.Conv2d(3, 64, 4, stride=4, bias=False)
        cls = 0.02 * torch.randn(64)
        assert torch.equal(emb.proj.weight, proj.weight)
        assert torch.equal(emb.cls.detach(), cls)
        assert emb.pos.std().item() == pytest.approx(0.02, rel=0.1)

    def test_invalid(self):
        with pytest.raises(ValueError):
            PatchEmbedding(10, 4, 3, 8)
        emb = PatchEmbedding(8, 4, 3, 6)
        with pytest.raises(ValueError):
            emb(torch.zeros(1, 3, 12, 12))
        with pytest.raises(ValueError):
            emb(torch.zeros(1, 1, 8, 8))


class TestTraining:
    def test_exact_procedure(self):
        images, labels = make_task(64, seed=10)
        torch.manual_seed(0)
        model = SmallResNet(1, 3, width=4)
        ref = copy.deepcopy(model)
        losses = train_classifier(model, images, labels, steps=5, batch_size=8, lr=1e-2, seed=11)
        gen = torch.Generator().manual_seed(11)
        opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
        ref.train()
        expected = []
        for _ in range(5):
            idx = torch.randint(0, 64, (8,), generator=gen)
            loss = F.cross_entropy(ref(images[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            expected.append(loss.item())
        assert isinstance(losses, tuple) and len(losses) == 5
        np.testing.assert_allclose(losses, expected, rtol=1e-5)
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p, q)

    def test_learns_translated_patterns(self):
        # float64 and lr 3e-3: the trajectory is the same on macOS arm64 and Linux aarch64 for 1, 2 and 4 threads
        # (test accuracy 0.945); over init/sampler seeds 0-19 the minimum is 0.8675, the mean 0.945.
        train_x, train_y = make_task(800, seed=1, dtype=torch.float64)
        test_x, test_y = make_task(400, seed=2, dtype=torch.float64)
        before = train_x.clone()
        torch.manual_seed(0)
        model = SmallResNet(1, 3, width=6).double()
        losses = train_classifier(model, train_x, train_y, steps=200, batch_size=32, lr=3e-3, seed=0)
        assert np.mean(losses[-20:]) < np.mean(losses[:20])
        assert accuracy(model, test_x, test_y) >= 0.85
        assert torch.equal(train_x, before)

    def test_invalid(self):
        images, labels = make_task(8)
        model = SmallResNet(1, 3, width=2)
        with pytest.raises(ValueError):
            train_classifier(model, images, labels, steps=0, batch_size=4, lr=0.1, seed=0)
        with pytest.raises(ValueError):
            train_classifier(model, images, labels, steps=1, batch_size=4, lr=0.0, seed=0)
        with pytest.raises(ValueError):
            train_classifier(model, images, labels[:5], steps=1, batch_size=4, lr=0.1, seed=0)

    def test_sets_train_mode_returns_floats_rejects_empty(self):
        images, labels = make_task(16, seed=3)
        torch.manual_seed(0)
        model = SmallResNet(1, 3, width=2).eval()
        losses = train_classifier(model, images, labels, steps=2, batch_size=4, lr=1e-2, seed=0)
        assert model.training
        assert all(type(v) is float for v in losses)
        with pytest.raises(ValueError):
            train_classifier(model, images[:0], labels[:0], steps=1, batch_size=4, lr=0.1, seed=0)


class TestAccuracy:
    def test_value_and_mode_restored(self):
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
            model.bias.zero_()
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0], [0.0, 3.0]])
        model.train()
        assert accuracy(model, x, torch.tensor([0, 1, 1, 1])) == 0.75
        assert model.training
        model.eval()
        accuracy(model, x, torch.tensor([0, 1, 0, 1]))
        assert not model.training

    def test_uses_eval_mode_statistics(self):
        torch.manual_seed(12)
        model = SmallResNet(1, 3, width=4)
        images, labels = make_task(16, seed=13)
        before = copy.deepcopy(model.state_dict())
        accuracy(model, images, labels)
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())

    def test_invalid(self):
        with pytest.raises(ValueError):
            accuracy(nn.Linear(2, 2), torch.zeros(3, 2), torch.zeros(2, dtype=torch.long))
        with pytest.raises(ValueError):
            accuracy(nn.Linear(2, 2), torch.zeros(0, 2), torch.zeros(0, dtype=torch.long))

    def test_eval_no_grad_float_and_restore_on_error(self):
        probe = Probe()
        model = nn.Sequential(nn.Linear(2, 2), probe).train()
        acc = accuracy(model, torch.eye(2), torch.tensor([0, 1]))
        assert type(acc) is float
        assert probe.seen == [(False, False)] and model.training
        with pytest.raises(RuntimeError, match="shape|size|mat"):
            accuracy(model, torch.zeros(2, 3), torch.zeros(2, dtype=torch.long))
        assert model.training
