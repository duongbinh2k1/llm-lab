"""2-D convolution in NumPy: output sizes, receptive fields, im2col and its adjoint col2im, a conv layer whose forward
and backward are matrix products, and max pooling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view  # noqa: F401  # used by im2col and max_pool2d_forward


@dataclass(frozen=True)
class ConvSpec:
    kernel: int
    stride: int = 1
    dilation: int = 1


@dataclass(frozen=True)
class ReceptiveField:
    size: int  # side of the input region one output position sees
    jump: int  # distance in input pixels between two neighbouring output positions


@dataclass(frozen=True)
class Conv2dCache:
    x_shape: tuple[int, int, int, int]  # (N, C, H, W) of the input
    cols: np.ndarray  # im2col of the input, (N, C * kh * kw, H_out * W_out)
    weight: np.ndarray  # (C_out, C, kh, kw)
    stride: int
    padding: int
    dilation: int


@dataclass(frozen=True)
class Conv2dGrads:
    dx: np.ndarray
    dweight: np.ndarray
    dbias: np.ndarray


@dataclass(frozen=True)
class MaxPoolCache:
    x_shape: tuple[int, int, int, int]
    argmax: np.ndarray  # (N, C, H_out, W_out) flat index (row * W + col) into each input plane
    kernel: int
    stride: int


def as_float_array(name: str, values: object) -> np.ndarray:
    """A finite float64 copy of values; ValueError if it is empty or contains NaN/inf."""
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a non-empty finite array")
    return arr


def _check_4d(name: str, arr: np.ndarray) -> None:
    if arr.ndim != 4:
        raise ValueError(f"{name} must have shape (N, C, H, W), got {arr.shape}")


def conv_output_size(size: int, kernel: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Output length along one axis: floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1.
    ValueError if size, kernel, stride or dilation < 1, padding < 0, or the result is < 1.
    """
    raise NotImplementedError


def receptive_fields(layers: Sequence[ConvSpec]) -> tuple[ReceptiveField, ...]:
    """Receptive field after each layer of a stack, starting from size 1, jump 1 before the first layer:
    size_l = size_{l-1} + dilation_l * (kernel_l - 1) * jump_{l-1}, jump_l = jump_{l-1} * stride_l.
    ValueError if layers is empty or a field is < 1.
    """
    raise NotImplementedError


def im2col(x: object, kernel_h: int, kernel_w: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> np.ndarray:
    """Unfold x of shape (N, C, H, W) into columns of shape (N, C * kernel_h * kernel_w, H_out * W_out).
    x is zero-padded by `padding` on every side; row index c * kernel_h * kernel_w + i * kernel_w + j holds input
    pixel (c, oh * stride + i * dilation, ow * stride + j * dilation) of the padded image for output position
    oh * W_out + ow. ValueError if x is not 4-D or sizes are invalid (as conv_output_size).
    """
    raise NotImplementedError


def col2im(
    cols: object,
    x_shape: Sequence[int],
    kernel_h: int,
    kernel_w: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> np.ndarray:
    """Adjoint of im2col: scatter-add every column entry back to the input pixel it was read from, drop the padding
    and return an array of shape x_shape. Pixels read by several windows receive the sum of their entries.
    ValueError if cols does not have the shape im2col would produce for x_shape.
    """
    raise NotImplementedError


def conv2d_forward(
    x: object,
    weight: object,
    bias: object | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> tuple[np.ndarray, Conv2dCache]:
    """torch.nn.functional.conv2d (cross-correlation, groups=1) as one matrix product per image:
    y[n] = weight.reshape(C_out, -1) @ im2col(x)[n] (+ bias[:, None]), reshaped to (N, C_out, H_out, W_out).
    weight has shape (C_out, C, kh, kw), bias (C_out,) or None (zeros). Returns (y, Conv2dCache).
    ValueError on mismatched channels or bias shape, non 4-D x or weight, or invalid sizes.
    """
    raise NotImplementedError


def conv2d_backward(grad_y: object, cache: Conv2dCache) -> Conv2dGrads:
    """Gradients of sum(grad_y * y): dweight = sum_n grad_y[n] @ cols[n].T, dbias = grad_y summed over (N, H, W),
    dx = col2im(weight.reshape(C_out, -1).T @ grad_y[n]). ValueError if grad_y is not finite or has the wrong shape.
    """
    raise NotImplementedError


def max_pool2d_forward(x: object, kernel: int, stride: int | None = None) -> tuple[np.ndarray, MaxPoolCache]:
    """Max pooling without padding (stride defaults to kernel). Each output is the maximum of its kernel x kernel
    window; argmax is the flat index row * W + col of that maximum in the input plane, the first one in row-major
    window order when there are ties. ValueError if x is not 4-D or sizes are invalid.
    """
    raise NotImplementedError


def max_pool2d_backward(grad_y: object, cache: MaxPoolCache) -> np.ndarray:
    """Gradient of sum(grad_y * y) wrt x: each output gradient is added to the input pixel its maximum came from
    (overlapping windows that share a maximum add up). ValueError if grad_y does not match the output shape.
    """
    raise NotImplementedError
