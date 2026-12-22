"""CNN building blocks in PyTorch: parameter and MAC counts, a ResNet basic block and a small ResNet, folding
BatchNorm into the preceding convolution, ViT patch embedding as a strided convolution, and a training loop."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: F401  # used by train_classifier
from torch import nn


@dataclass(frozen=True)
class ConvCost:
    params: int
    macs: int  # multiply-accumulates for one image


def _check_positive(**sizes: int) -> None:
    for name, value in sizes.items():
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")


def conv_cost(
    c_in: int, c_out: int, kernel: int, h_out: int, w_out: int, groups: int = 1, bias: bool = True
) -> ConvCost:
    """Parameters and MACs of one Conv2d with a square kernel, for one image:
    params = c_out * (c_in // groups) * kernel**2 (+ c_out if bias),
    macs = h_out * w_out * c_out * (c_in // groups) * kernel**2 (the bias add is not counted).
    ValueError if a size is < 1 or groups does not divide both c_in and c_out.
    """
    raise NotImplementedError


def count_macs(model: nn.Module, inputs: torch.Tensor) -> int:
    """MACs of one forward pass of model(inputs), batch included, counted with forward hooks on every nn.Conv2d
    (output.numel() * (in_channels // groups) * kh * kw) and nn.Linear (output.numel() * in_features); other modules
    count 0. Runs under torch.no_grad(); every hook is removed before returning, even if forward raises.
    """
    raise NotImplementedError


class ResidualBlock(nn.Module):
    """ResNet basic block. Submodules, in this order: conv1 = Conv2d(c_in, c_out, 3, stride, padding=1, bias=False),
    bn1 = BatchNorm2d(c_out), conv2 = Conv2d(c_out, c_out, 3, padding=1, bias=False), bn2 = BatchNorm2d(c_out),
    shortcut = nn.Identity() if stride == 1 and c_in == c_out, else nn.Sequential(Conv2d(c_in, c_out, 1, stride,
    bias=False), BatchNorm2d(c_out)). forward: relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x)).
    ValueError if a size is < 1.
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class SmallResNet(nn.Module):
    """stem = Sequential(Conv2d(in_channels, width, 3, padding=1, bias=False), BatchNorm2d(width), ReLU()),
    layer1 = ResidualBlock(width, width, 1), layer2 = ResidualBlock(width, 2 * width, 2),
    pool = AdaptiveAvgPool2d(1), head = Linear(2 * width, num_classes); created in this order.
    forward(x) of shape (B, in_channels, H, W) returns logits (B, num_classes). ValueError if a size is < 1.
    """

    def __init__(self, in_channels: int, num_classes: int, width: int = 16) -> None:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def fold_batchnorm(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """A new Conv2d (same in/out channels, kernel, stride, padding, dilation, groups, dtype, with a bias) equal to
    bn(conv(x)) with bn in eval mode: scale = bn.weight / sqrt(bn.running_var + bn.eps),
    weight = conv.weight * scale[:, None, None, None], bias = (conv.bias or 0 - bn.running_mean) * scale + bn.bias.
    The inputs are not modified. ValueError if bn.num_features != conv.out_channels, bn has no running statistics,
    or bn is not affine.
    """
    raise NotImplementedError


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split images (B, C, H, W) into non-overlapping patch_size x patch_size patches in row-major order and flatten
    each one in (channel, row, column) order: result (B, (H // P) * (W // P), C * P * P). Returns a new tensor.
    ValueError if images is not 4-D, patch_size < 1, or P does not divide H and W.
    """
    raise NotImplementedError


class PatchEmbedding(nn.Module):
    """ViT/CLIP patch embedding. Created in this order: proj = Conv2d(in_channels, dim, patch_size,
    stride=patch_size, bias=False), cls = Parameter(0.02 * randn(dim)), pos = Parameter(0.02 * randn(N + 1, dim))
    with N = (image_size // patch_size) ** 2. forward(images (B, C, image_size, image_size)) returns (B, N + 1, dim):
    the cls vector followed by proj(images) flattened over the patch grid in row-major order, plus pos.
    ValueError at construction if a size is < 1 or patch_size does not divide image_size, and in forward if the
    images do not have shape (B, in_channels, image_size, image_size).
    """

    def __init__(self, image_size: int, patch_size: int, in_channels: int, dim: int) -> None:
        raise NotImplementedError

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def train_classifier(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[float, ...]:
    """Train in place and return the loss of every step. Procedure: model.train(); gen =
    torch.Generator().manual_seed(seed); opt = torch.optim.Adam(model.parameters(), lr=lr); each step:
    idx = torch.randint(0, len(images), (batch_size,), generator=gen), loss = F.cross_entropy(model(images[idx]),
    labels[idx]), opt.zero_grad(), loss.backward(), opt.step(). ValueError if steps, batch_size < 1, lr <= 0, or
    images and labels differ in length.
    """
    raise NotImplementedError


def accuracy(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of argmax(model(images)) == labels, computed in eval mode under torch.no_grad(); the model's
    previous training flag is restored afterwards (also when forward raises). ValueError if lengths differ or 0.
    """
    raise NotImplementedError
