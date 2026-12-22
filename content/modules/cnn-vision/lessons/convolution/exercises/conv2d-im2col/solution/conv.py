"""2-D convolution in NumPy: output sizes, receptive fields, im2col and its adjoint col2im, a conv layer whose forward
and backward are matrix products, and max pooling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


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
    if size < 1 or kernel < 1 or stride < 1 or dilation < 1 or padding < 0:
        raise ValueError("need size, kernel, stride, dilation >= 1 and padding >= 0")
    out = (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    if out < 1:
        raise ValueError(f"kernel of extent {dilation * (kernel - 1) + 1} does not fit in {size + 2 * padding}")
    return out


def receptive_fields(layers: Sequence[ConvSpec]) -> tuple[ReceptiveField, ...]:
    """Receptive field after each layer of a stack, starting from size 1, jump 1 before the first layer:
    size_l = size_{l-1} + dilation_l * (kernel_l - 1) * jump_{l-1}, jump_l = jump_{l-1} * stride_l.
    ValueError if layers is empty or a field is < 1.
    """
    if len(layers) == 0:
        raise ValueError("layers must not be empty")
    size, jump = 1, 1
    out = []
    for spec in layers:
        if spec.kernel < 1 or spec.stride < 1 or spec.dilation < 1:
            raise ValueError(f"invalid layer {spec}")
        size += spec.dilation * (spec.kernel - 1) * jump
        jump *= spec.stride
        out.append(ReceptiveField(size=size, jump=jump))
    return tuple(out)


def im2col(x: object, kernel_h: int, kernel_w: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> np.ndarray:
    """Unfold x of shape (N, C, H, W) into columns of shape (N, C * kernel_h * kernel_w, H_out * W_out).
    x is zero-padded by `padding` on every side; row index c * kernel_h * kernel_w + i * kernel_w + j holds input
    pixel (c, oh * stride + i * dilation, ow * stride + j * dilation) of the padded image for output position
    oh * W_out + ow. ValueError if x is not 4-D or sizes are invalid (as conv_output_size).
    """
    arr = as_float_array("x", x)
    _check_4d("x", arr)
    n, c, h, w = arr.shape
    h_out = conv_output_size(h, kernel_h, stride, padding, dilation)
    w_out = conv_output_size(w, kernel_w, stride, padding, dilation)
    padded = np.pad(arr, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    ext_h, ext_w = dilation * (kernel_h - 1) + 1, dilation * (kernel_w - 1) + 1
    windows = sliding_window_view(padded, (ext_h, ext_w), axis=(2, 3))  # (N, C, Hp-eh+1, Wp-ew+1, eh, ew)
    windows = windows[:, :, ::stride, ::stride, ::dilation, ::dilation][:, :, :h_out, :w_out]
    # (N, C, H_out, W_out, kh, kw) -> (N, C, kh, kw, H_out, W_out)
    return windows.transpose(0, 1, 4, 5, 2, 3).reshape(n, c * kernel_h * kernel_w, h_out * w_out).copy()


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
    arr = as_float_array("cols", cols)
    if len(x_shape) != 4:
        raise ValueError("x_shape must have 4 entries")
    n, c, h, w = (int(v) for v in x_shape)
    h_out = conv_output_size(h, kernel_h, stride, padding, dilation)
    w_out = conv_output_size(w, kernel_w, stride, padding, dilation)
    if arr.shape != (n, c * kernel_h * kernel_w, h_out * w_out):
        raise ValueError(f"cols has shape {arr.shape}, expected {(n, c * kernel_h * kernel_w, h_out * w_out)}")
    blocks = arr.reshape(n, c, kernel_h, kernel_w, h_out, w_out)
    padded = np.zeros((n, c, h + 2 * padding, w + 2 * padding))
    for i in range(kernel_h):
        r0 = i * dilation
        for j in range(kernel_w):
            c0 = j * dilation
            padded[:, :, r0 : r0 + stride * h_out : stride, c0 : c0 + stride * w_out : stride] += blocks[:, :, i, j]
    return padded[:, :, padding : padding + h, padding : padding + w].copy()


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
    arr = as_float_array("x", x)
    w = as_float_array("weight", weight)
    _check_4d("x", arr)
    _check_4d("weight", w)
    c_out, c_in, kh, kw = w.shape
    if arr.shape[1] != c_in:
        raise ValueError(f"x has {arr.shape[1]} channels, weight expects {c_in}")
    b = np.zeros(c_out) if bias is None else as_float_array("bias", bias)
    if b.shape != (c_out,):
        raise ValueError(f"bias must have shape ({c_out},)")
    n, _, h, wd = arr.shape
    h_out = conv_output_size(h, kh, stride, padding, dilation)
    w_out = conv_output_size(wd, kw, stride, padding, dilation)
    cols = im2col(arr, kh, kw, stride, padding, dilation)
    y = np.matmul(w.reshape(c_out, -1), cols) + b[:, None]
    cache = Conv2dCache(
        x_shape=(n, c_in, h, wd), cols=cols, weight=w, stride=stride, padding=padding, dilation=dilation
    )
    return y.reshape(n, c_out, h_out, w_out), cache


def conv2d_backward(grad_y: object, cache: Conv2dCache) -> Conv2dGrads:
    """Gradients of sum(grad_y * y): dweight = sum_n grad_y[n] @ cols[n].T, dbias = grad_y summed over (N, H, W),
    dx = col2im(weight.reshape(C_out, -1).T @ grad_y[n]). ValueError if grad_y is not finite or has the wrong shape.
    """
    g = as_float_array("grad_y", grad_y)
    n, _, h, w = cache.x_shape
    c_out, _, kh, kw = cache.weight.shape
    h_out = conv_output_size(h, kh, cache.stride, cache.padding, cache.dilation)
    w_out = conv_output_size(w, kw, cache.stride, cache.padding, cache.dilation)
    if g.shape != (n, c_out, h_out, w_out):
        raise ValueError(f"grad_y has shape {g.shape}, expected {(n, c_out, h_out, w_out)}")
    g2 = g.reshape(n, c_out, -1)
    dweight = np.einsum("nop,nkp->ok", g2, cache.cols).reshape(cache.weight.shape)
    dbias = g2.sum(axis=(0, 2))
    dcols = np.matmul(cache.weight.reshape(c_out, -1).T, g2)
    dx = col2im(dcols, cache.x_shape, kh, kw, cache.stride, cache.padding, cache.dilation)
    return Conv2dGrads(dx=dx, dweight=dweight, dbias=dbias)


def max_pool2d_forward(x: object, kernel: int, stride: int | None = None) -> tuple[np.ndarray, MaxPoolCache]:
    """Max pooling without padding (stride defaults to kernel). Each output is the maximum of its kernel x kernel
    window; argmax is the flat index row * W + col of that maximum in the input plane, the first one in row-major
    window order when there are ties. ValueError if x is not 4-D or sizes are invalid.
    """
    arr = as_float_array("x", x)
    _check_4d("x", arr)
    step = kernel if stride is None else stride
    n, c, h, w = arr.shape
    h_out = conv_output_size(h, kernel, step)
    w_out = conv_output_size(w, kernel, step)
    windows = sliding_window_view(arr, (kernel, kernel), axis=(2, 3))[:, :, ::step, ::step][:, :, :h_out, :w_out]
    flat = windows.reshape(n, c, h_out, w_out, kernel * kernel)
    local = flat.argmax(axis=-1)  # first maximum in row-major order
    rows = np.arange(h_out)[:, None] * step + local // kernel
    cols = np.arange(w_out)[None, :] * step + local % kernel
    y = np.take_along_axis(flat, local[..., None], axis=-1)[..., 0]
    return y, MaxPoolCache(x_shape=(n, c, h, w), argmax=rows * w + cols, kernel=kernel, stride=step)


def max_pool2d_backward(grad_y: object, cache: MaxPoolCache) -> np.ndarray:
    """Gradient of sum(grad_y * y) wrt x: each output gradient is added to the input pixel its maximum came from
    (overlapping windows that share a maximum add up). ValueError if grad_y does not match the output shape.
    """
    g = as_float_array("grad_y", grad_y)
    if g.shape != cache.argmax.shape:
        raise ValueError(f"grad_y has shape {g.shape}, expected {cache.argmax.shape}")
    n, c, h, w = cache.x_shape
    dx = np.zeros((n * c, h * w))
    rows = np.repeat(np.arange(n * c), g.shape[2] * g.shape[3])
    np.add.at(dx, (rows, cache.argmax.reshape(-1)), g.reshape(-1))
    return dx.reshape(n, c, h, w)
