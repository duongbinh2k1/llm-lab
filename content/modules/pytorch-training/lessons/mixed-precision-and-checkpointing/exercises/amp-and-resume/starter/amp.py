"""Dynamic loss scaling, an autocast training step, exact checkpoint/resume and activation checkpointing."""

from __future__ import annotations

import math  # noqa: F401 (math.inf for a skipped step)
import os
import random  # noqa: F401 (random.getstate / random.setstate)
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path  # noqa: F401 (the .tmp sibling of the checkpoint path)

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint  # noqa: F401 (you will need it)

CHECKPOINT_KEYS = ("step", "model", "optimizer", "scheduler", "scaler", "rng")


@dataclass(frozen=True)
class AmpStepResult:
    loss: float  # unscaled loss of the step, as computed in the forward
    skipped: bool  # True if a non-finite gradient was found and optimizer.step() was not called
    scale: float  # loss scale used for this step (before update)
    grad_norm: float  # global gradient norm after unscaling (inf if skipped)


class DynamicLossScaler:
    """The state machine of torch.amp.GradScaler, on Python floats.

    scale starts at init_scale. update(found_inf): if found_inf, scale *= backoff_factor and the growth tracker
    resets to 0; otherwise the tracker increases by 1 and, when it reaches growth_interval, scale *= growth_factor
    and the tracker resets to 0. ValueError if init_scale <= 0, growth_factor <= 1, backoff_factor not in (0, 1)
    or growth_interval < 1.
    """

    def __init__(
        self,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ) -> None:
        if init_scale <= 0 or growth_factor <= 1 or not 0 < backoff_factor < 1 or growth_interval < 1:
            raise ValueError("invalid loss scaler settings")
        self._scale = float(init_scale)
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._growth_tracker = 0

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def growth_tracker(self) -> int:
        return self._growth_tracker

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """loss * scale (a new tensor; backward of it gives gradients multiplied by scale)."""
        raise NotImplementedError

    def unscale_(self, params: Iterable[torch.Tensor]) -> bool:
        """Multiply every existing .grad in place by 1 / scale; parameters without a gradient are skipped. Return True
        if any gradient contains inf or NaN.
        """
        raise NotImplementedError

    def update(self, found_inf: bool) -> None:
        """Advance the state machine by one step (see the class docstring)."""
        raise NotImplementedError

    def state_dict(self) -> dict[str, float | int]:
        """Same keys as torch.amp.GradScaler.state_dict(): scale, growth_factor, backoff_factor, growth_interval,
        _growth_tracker.
        """
        raise NotImplementedError

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        """Restore every field written by state_dict()."""
        raise NotImplementedError


def amp_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: DynamicLossScaler,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    max_grad_norm: float,
    dtype: torch.dtype | None = torch.bfloat16,
) -> AmpStepResult:
    """One mixed-precision step on CPU, in this order: optimizer.zero_grad(set_to_none=True); forward
    loss = loss_fn(model(inputs), targets) inside torch.autocast("cpu", dtype=dtype) (autocast disabled when dtype is
    None); outside autocast, backward of scaler.scale_loss(loss.float()); found_inf = scaler.unscale_(
    model.parameters()); if found_inf skip the optimizer step (grad_norm = inf), else grad_norm =
    clip_grad_norm_(model.parameters(), max_grad_norm) and optimizer.step(); finally scaler.update(found_inf).
    ValueError if max_grad_norm <= 0.
    """
    raise NotImplementedError


def batch_indices(n: int, batch_size: int, seed: int, step: int) -> torch.Tensor:
    """Example indices of global step `step` (drop_last): batches_per_epoch = n // batch_size, epoch, b =
    divmod(step, batches_per_epoch), order = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch)),
    return order[b * batch_size:(b + 1) * batch_size]. The data position is fully determined by step.
    ValueError if batch_size < 1, n < batch_size or step < 0.
    """
    raise NotImplementedError


def _numpy_state() -> tuple[str, torch.Tensor, int, int, float]:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return str(name), torch.from_numpy(np.asarray(keys, dtype=np.int64)), int(pos), int(has_gauss), float(cached)


def _set_numpy_state(state: Sequence[object]) -> None:
    name, keys, pos, has_gauss, cached = state
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, cached))  # type: ignore[union-attr]


def save_checkpoint(
    path: str | os.PathLike[str],
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: DynamicLossScaler,
    step: int,
) -> None:
    """Write everything needed to continue bit-for-bit: {"step": step, "model": model.state_dict(), "optimizer":
    optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "rng": {"torch":
    torch.get_rng_state(), "python": random.getstate(), "numpy": (name, keys as an int64 tensor, pos, has_gauss,
    cached_gaussian)}}. Atomic: torch.save to path + ".tmp" in the same directory, then os.replace onto path.
    """
    raise NotImplementedError


def load_checkpoint(
    path: str | os.PathLike[str],
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: DynamicLossScaler,
) -> int:
    """Load a file written by save_checkpoint with torch.load(path, weights_only=True), restore model, optimizer,
    scheduler, scaler and the three RNG states, and return the saved step. ValueError if a top-level key is missing.
    """
    raise NotImplementedError


def saved_activation_bytes(fn: Callable[[], torch.Tensor], params: Iterable[torch.Tensor]) -> int:
    """Run fn() under torch.autograd.graph.saved_tensors_hooks and return the bytes of the distinct storages that
    autograd saved for backward (storage identified by untyped_storage().data_ptr(), size by its nbytes()),
    excluding the storages of params (weights are saved too but cost no extra memory).
    """
    raise NotImplementedError


def checkpointed_sequential(blocks: Sequence[nn.Module], x: torch.Tensor, segments: int) -> torch.Tensor:
    """Apply blocks in order, split into `segments` consecutive groups whose sizes differ by at most one (the first
    len(blocks) % segments groups get the extra block, like np.array_split), each group run through
    torch.utils.checkpoint.checkpoint(..., use_reentrant=False) so only its input is kept for backward.
    ValueError unless 1 <= segments <= len(blocks).
    """
    raise NotImplementedError
