"""A frozen output head whose width is not a multiple of 64 runs its matmuls on a padded width. cuBLAS keeps its aligned
Blackwell kernels for widths it can load in 16-byte vectors; Inkling-2-Mini's 200,058 columns fall to an Ampere kernel."""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag

_ALIGN = 64
# Rows of the gradient copied into the padded layout at once: a plane of this many rows by the padded width.
_BACKWARD_CHUNK_ROWS = 4096


def padded_width(columns: int) -> int:
    return -(-columns // _ALIGN) * _ALIGN


class _PaddedHeadLinear(torch.autograd.Function):
    """``hidden @ weight.T`` against ``padded_weight`` ``[padded, H]`` whose first ``columns`` rows are the head, and its
    gradient for the hidden states alone (the head is frozen). The result is the first ``columns`` of the padded plane."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, padded_weight: torch.Tensor, columns: int) -> torch.Tensor:
        ctx.save_for_backward(padded_weight)
        ctx.columns, ctx.hidden_dtype = columns, hidden.dtype
        lead = hidden.shape[:-1]
        plane = torch.mm(hidden.reshape(-1, hidden.shape[-1]), padded_weight.t())
        return plane.view(*lead, plane.shape[-1])[..., :columns]

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (padded_weight,) = ctx.saved_tensors
        columns = ctx.columns
        flat = grad.reshape(-1, columns)
        rows = flat.shape[0]
        grad_hidden = torch.empty(rows, padded_weight.shape[1], dtype=ctx.hidden_dtype, device=grad.device)
        chunk = torch.empty(min(rows, _BACKWARD_CHUNK_ROWS), padded_weight.shape[0], dtype=padded_weight.dtype, device=grad.device)
        for start in range(0, rows, _BACKWARD_CHUNK_ROWS):
            part = chunk[: min(_BACKWARD_CHUNK_ROWS, rows - start)]
            part[:, :columns].copy_(flat[start : start + part.shape[0]])
            part[:, columns:].zero_()
            torch.mm(part, padded_weight, out=grad_hidden[start : start + part.shape[0]])
        return grad_hidden.view(*grad.shape[:-1], -1), None, None


def _padded_weight(head: nn.Linear) -> torch.Tensor:
    """The head's weight as the first rows of a zero-padded storage, which ``head.weight`` stays a view of, so the weight
    is held once. Done at the first use, and again if a cast or load replaced the parameter's storage."""
    weight = head.weight
    columns, width = weight.shape
    padded = padded_width(columns)
    needed = (weight.storage_offset() + padded * width) * weight.element_size()
    if weight.untyped_storage().nbytes() < needed:
        storage = torch.zeros(padded, width, dtype=weight.dtype, device=weight.device)
        storage[:columns].copy_(weight.detach())
        weight.data = storage[:columns]
    return weight.detach().as_strided((padded, width), (width, 1), weight.storage_offset())


def _padded_forward(head: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
    weight = head.weight
    if (
        not env_flag("HALO_PAD_HEAD", True)
        or weight.requires_grad
        or head.bias is not None
        or not weight.is_cuda
        or type(weight.data) is not torch.Tensor
        or not weight.is_contiguous()
        or hidden.dtype != weight.dtype
        or torch.is_autocast_enabled()
        or padded_width(weight.shape[0]) == weight.shape[0]
    ):
        return F.linear(hidden, weight, head.bias)
    return _PaddedHeadLinear.apply(hidden, _padded_weight(head), weight.shape[0])


def install_padded_head(head: nn.Module) -> None:
    """Route a plain ``nn.Linear`` head's forward through the padded matmuls where they apply (a frozen, unbiased, CUDA
    head of the run dtype and an unaligned width), else the ordinary linear. ``HALO_PAD_HEAD=0`` turns it off."""
    if isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward and "forward" not in vars(head):
        head.forward = types.MethodType(_padded_forward, head)
