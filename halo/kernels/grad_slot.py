"""Gradient slots (``HALO_GATE_GRAD_ACCUM``, off by default): an fp32 tensor whose every consumer is a Halo Function
that takes a slot gets its gradient summed inside those Functions' backward kernels, not by autograd's input buffer.

Autograd sums a tensor's gradients in its input buffer as its consumers' backward nodes run: the first is stored, each
later one is added (``old + new``, one fp32 rounding; the add commutes). A slot does the same in the same order: every
consumer joins the slot in forward; in backward the first to run writes its gradient into a fresh buffer, each later
one adds its gradient into the buffer in its own kernel (``add.rn.f32``, never contracted into an FMA) and hands
autograd ``None``, and the last hands autograd the buffer. The sum is then the input buffer's, bit for bit, without
guessing the order. A slot holds only while every consumer of the tensor joins it, so the slots are opened around
calls known to be the tensor's only consumers (:func:`grad_slots`) and looked up by identity (:func:`slot_for`)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator

import torch

from halo.env import env_flag

_SLOTS: contextvars.ContextVar[dict[int, tuple[torch.Tensor, GradSlot]] | None] = contextvars.ContextVar(
    "halo_grad_slots", default=None
)


def uses_gate_grad_accum() -> bool:
    return env_flag("HALO_GATE_GRAD_ACCUM", False)


class GradSlot:
    """One tensor's running gradient: ``expected`` consumers joined in forward, ``arrived`` of them run backward."""

    __slots__ = ("arrived", "buffer", "expected")

    def __init__(self) -> None:
        self.expected, self.arrived, self.buffer = 0, 0, None

    def join(self) -> GradSlot:
        self.expected += 1
        return self

    def settle(self, buffer: torch.Tensor) -> torch.Tensor | None:
        """After a consumer wrote (first) or added into ``buffer``: ``None`` until the last consumer, which gets the
        sum; the slot is then empty again (a retained graph's next backward starts over)."""
        self.arrived += 1
        if self.arrived < self.expected:
            self.buffer = buffer
            return None
        self.arrived, self.buffer = 0, None
        return buffer


@contextlib.contextmanager
def grad_slots(*tensors: torch.Tensor | None) -> Iterator[None]:
    """A slot for each fp32 tensor that requires a gradient, for the calls in the block, which must be its only
    consumers. With the switch off or grad mode off, none."""
    if not (uses_gate_grad_accum() and torch.is_grad_enabled()):
        yield
        return
    slots = {
        id(t): (t, GradSlot()) for t in tensors if t is not None and t.requires_grad and t.dtype == torch.float32
    }
    token = _SLOTS.set(slots)
    try:
        yield
    finally:
        _SLOTS.reset(token)


def slot_for(tensor: torch.Tensor) -> GradSlot | None:
    """``tensor``'s slot in the open :func:`grad_slots` block, if any."""
    slots = _SLOTS.get()
    if not slots:
        return None
    entry = slots.get(id(tensor))
    return entry[1] if entry is not None and entry[0] is tensor else None
