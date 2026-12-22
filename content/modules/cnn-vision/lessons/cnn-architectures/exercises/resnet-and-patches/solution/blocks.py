"""CNN building blocks in PyTorch: parameter and MAC counts, a ResNet basic block and a small ResNet, folding
BatchNorm into the preceding convolution, ViT patch embedding as a strided convolution, and a training loop."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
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
    _check_positive(c_in=c_in, c_out=c_out, kernel=kernel, h_out=h_out, w_out=w_out, groups=groups)
    if c_in % groups or c_out % groups:
        raise ValueError("groups must divide c_in and c_out")
    per_output = (c_in // groups) * kernel * kernel
    params = c_out * per_output + (c_out if bias else 0)
    return ConvCost(params=params, macs=h_out * w_out * c_out * per_output)


def count_macs(model: nn.Module, inputs: torch.Tensor) -> int:
    """MACs of one forward pass of model(inputs), batch included, counted with forward hooks on every nn.Conv2d
    (output.numel() * (in_channels // groups) * kh * kw) and nn.Linear (output.numel() * in_features); other modules
    count 0. Runs under torch.no_grad(); every hook is removed before returning, even if forward raises.
    """
    total = [0]

    def conv_hook(module: nn.Module, args: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        assert isinstance(module, nn.Conv2d)
        kh, kw = module.kernel_size
        total[0] += out.numel() * (module.in_channels // module.groups) * kh * kw

    def linear_hook(module: nn.Module, args: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        assert isinstance(module, nn.Linear)
        total[0] += out.numel() * module.in_features

    handles = []
    try:
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                handles.append(module.register_forward_hook(conv_hook))
            elif isinstance(module, nn.Linear):
                handles.append(module.register_forward_hook(linear_hook))
        with torch.no_grad():
            model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    return total[0]


class ResidualBlock(nn.Module):
    """ResNet basic block. Submodules, in this order: conv1 = Conv2d(c_in, c_out, 3, stride, padding=1, bias=False),
    bn1 = BatchNorm2d(c_out), conv2 = Conv2d(c_out, c_out, 3, padding=1, bias=False), bn2 = BatchNorm2d(c_out),
    shortcut = nn.Identity() if stride == 1 and c_in == c_out, else nn.Sequential(Conv2d(c_in, c_out, 1, stride,
    bias=False), BatchNorm2d(c_out)). forward: relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x)).
    ValueError if a size is < 1.
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        _check_positive(c_in=c_in, c_out=c_out, stride=stride)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut: nn.Module
        if stride == 1 and c_in == c_out:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(h)) + self.shortcut(x))


class SmallResNet(nn.Module):
    """stem = Sequential(Conv2d(in_channels, width, 3, padding=1, bias=False), BatchNorm2d(width), ReLU()),
    layer1 = ResidualBlock(width, width, 1), layer2 = ResidualBlock(width, 2 * width, 2),
    pool = AdaptiveAvgPool2d(1), head = Linear(2 * width, num_classes); created in this order.
    forward(x) of shape (B, in_channels, H, W) returns logits (B, num_classes). ValueError if a size is < 1.
    """

    def __init__(self, in_channels: int, num_classes: int, width: int = 16) -> None:
        super().__init__()
        _check_positive(in_channels=in_channels, num_classes=num_classes, width=width)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()
        )
        self.layer1 = ResidualBlock(width, width, 1)
        self.layer2 = ResidualBlock(width, 2 * width, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(2 * width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer2(self.layer1(self.stem(x)))
        return self.head(self.pool(h).flatten(1))


def fold_batchnorm(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """A new Conv2d (same in/out channels, kernel, stride, padding, dilation, groups, dtype, with a bias) equal to
    bn(conv(x)) with bn in eval mode: scale = bn.weight / sqrt(bn.running_var + bn.eps),
    weight = conv.weight * scale[:, None, None, None], bias = (conv.bias or 0 - bn.running_mean) * scale + bn.bias.
    The inputs are not modified. ValueError if bn.num_features != conv.out_channels, bn has no running statistics,
    or bn is not affine.
    """
    if bn.num_features != conv.out_channels:
        raise ValueError("bn.num_features must equal conv.out_channels")
    if bn.running_mean is None or bn.running_var is None or bn.weight is None or bn.bias is None:
        raise ValueError("bn must be affine and track running statistics")
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,  # type: ignore[arg-type]
        stride=conv.stride,  # type: ignore[arg-type]
        padding=conv.padding,  # type: ignore[arg-type]
        dilation=conv.dilation,  # type: ignore[arg-type]
        groups=conv.groups,
        bias=True,
        dtype=conv.weight.dtype,
    )
    with torch.no_grad():
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        old_bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        fused.weight.copy_(conv.weight * scale[:, None, None, None])
        fused.bias.copy_((old_bias - bn.running_mean) * scale + bn.bias)
    return fused


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split images (B, C, H, W) into non-overlapping patch_size x patch_size patches in row-major order and flatten
    each one in (channel, row, column) order: result (B, (H // P) * (W // P), C * P * P). Returns a new tensor.
    ValueError if images is not 4-D, patch_size < 1, or P does not divide H and W.
    """
    if images.ndim != 4:
        raise ValueError("images must have shape (B, C, H, W)")
    _check_positive(patch_size=patch_size)
    b, c, h, w = images.shape
    if h % patch_size or w % patch_size:
        raise ValueError(f"patch_size {patch_size} must divide the image size {h}x{w}")
    gh, gw = h // patch_size, w // patch_size
    grid = images.reshape(b, c, gh, patch_size, gw, patch_size)
    return grid.permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * patch_size * patch_size).clone()


class PatchEmbedding(nn.Module):
    """ViT/CLIP patch embedding. Created in this order: proj = Conv2d(in_channels, dim, patch_size,
    stride=patch_size, bias=False), cls = Parameter(0.02 * randn(dim)), pos = Parameter(0.02 * randn(N + 1, dim))
    with N = (image_size // patch_size) ** 2. forward(images (B, C, image_size, image_size)) returns (B, N + 1, dim):
    the cls vector followed by proj(images) flattened over the patch grid in row-major order, plus pos.
    ValueError at construction if a size is < 1 or patch_size does not divide image_size, and in forward if the
    images do not have shape (B, in_channels, image_size, image_size).
    """

    def __init__(self, image_size: int, patch_size: int, in_channels: int, dim: int) -> None:
        super().__init__()
        _check_positive(image_size=image_size, patch_size=patch_size, in_channels=in_channels, dim=dim)
        if image_size % patch_size:
            raise ValueError("patch_size must divide image_size")
        self.image_size = image_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, dim, patch_size, stride=patch_size, bias=False)
        self.cls = nn.Parameter(0.02 * torch.randn(dim))
        self.pos = nn.Parameter(0.02 * torch.randn(self.num_patches + 1, dim))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        expected = (self.proj.in_channels, self.image_size, self.image_size)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"images must have shape (B, {expected[0]}, {expected[1]}, {expected[2]})")
        patches = self.proj(images).flatten(2).transpose(1, 2)  # (B, N, dim)
        cls = self.cls.expand(images.shape[0], 1, -1)
        return torch.cat([cls, patches], dim=1) + self.pos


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
    _check_positive(steps=steps, batch_size=batch_size)
    if not lr > 0:
        raise ValueError("lr must be > 0")
    if images.shape[0] != labels.shape[0] or images.shape[0] == 0:
        raise ValueError("images and labels must be non-empty and have the same length")
    model.train()
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, images.shape[0], (batch_size,), generator=gen)
        loss = F.cross_entropy(model(images[idx]), labels[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return tuple(losses)


def accuracy(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of argmax(model(images)) == labels, computed in eval mode under torch.no_grad(); the model's
    previous training flag is restored afterwards (also when forward raises). ValueError if lengths differ or 0.
    """
    if images.shape[0] != labels.shape[0] or images.shape[0] == 0:
        raise ValueError("images and labels must be non-empty and have the same length")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            pred = model(images).argmax(dim=1)
    finally:
        model.train(was_training)
    return float((pred == labels).double().mean().item())
