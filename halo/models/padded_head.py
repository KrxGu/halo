"""A frozen output head whose width is not a multiple of 64 runs its matmuls on a padded width. cuBLAS keeps its aligned
Blackwell kernels for widths it can load in 16-byte vectors; Inkling-2-Mini's 200,058 columns fall to an Ampere kernel."""

from __future__ import annotations

import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.fused_ce_head import loss_gradient, row_statistics
from halo.kernels.head_softcap import softcap_backward, softcap_forward, softcap_loss_backward
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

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
        chunk = torch.empty(
            min(rows, _BACKWARD_CHUNK_ROWS), padded_weight.shape[0], dtype=padded_weight.dtype, device=grad.device
        )
        for start in range(0, rows, _BACKWARD_CHUNK_ROWS):
            part = chunk[: min(_BACKWARD_CHUNK_ROWS, rows - start)]
            part[:, :columns].copy_(flat[start : start + part.shape[0]])
            part[:, columns:].zero_()
            torch.mm(part, padded_weight, out=grad_hidden[start : start + part.shape[0]])
        return grad_hidden.view(*grad.shape[:-1], -1), None, None


class _PaddedSoftcapHeadLinear(torch.autograd.Function):
    """``tanh((hidden @ weight.T).float() / cap) * cap``, the padded head and its logit softcap, with the softcap's
    passes fused into one kernel per direction. Saves the bf16 plane instead of the fp32 tanh; the backward writes the
    bf16 gradient into the padded chunk the matmul reads, so its bits and chunking are :class:`_PaddedHeadLinear`'s."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, padded_weight: torch.Tensor, columns: int, cap: float) -> torch.Tensor:
        lead = hidden.shape[:-1]
        plane = torch.mm(hidden.reshape(-1, hidden.shape[-1]), padded_weight.t())
        ctx.save_for_backward(padded_weight, plane)
        ctx.cap, ctx.hidden_dtype = cap, hidden.dtype
        return softcap_forward(plane, columns, cap).view(*lead, columns)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        padded_weight, plane = ctx.saved_tensors
        flat = grad.reshape(-1, grad.shape[-1]).contiguous()
        rows = flat.shape[0]
        grad_hidden = torch.empty(rows, padded_weight.shape[1], dtype=ctx.hidden_dtype, device=grad.device)
        chunk = torch.empty(
            min(rows, _BACKWARD_CHUNK_ROWS), padded_weight.shape[0], dtype=padded_weight.dtype, device=grad.device
        )
        for start in range(0, rows, _BACKWARD_CHUNK_ROWS):
            stop = min(start + _BACKWARD_CHUNK_ROWS, rows)
            part = chunk[: stop - start]
            softcap_backward(plane[start:stop], flat[start:stop], ctx.cap, part)
            torch.mm(part, padded_weight, out=grad_hidden[start:stop])
        return grad_hidden.view(*grad.shape[:-1], -1), None, None, None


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


def _pads(head: nn.Linear, hidden: torch.Tensor) -> bool:
    weight = head.weight
    return not (
        not env_flag("HALO_PAD_HEAD", True)
        or weight.requires_grad
        or head.bias is not None
        or not weight.is_cuda
        or type(weight.data) is not torch.Tensor
        or not weight.is_contiguous()
        or hidden.dtype != weight.dtype
        or torch.is_autocast_enabled()
        or padded_width(weight.shape[0]) == weight.shape[0]
    )


def _padded_forward(head: nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
    if not _pads(head, hidden):
        return F.linear(hidden, head.weight, head.bias)
    return _PaddedHeadLinear.apply(hidden, _padded_weight(head), head.weight.shape[0])


def install_padded_head(head: nn.Module) -> None:
    """Route a plain ``nn.Linear`` head's forward through the padded matmuls where they apply (a frozen, unbiased, CUDA
    head of the run dtype and an unaligned width), else the ordinary linear. ``HALO_PAD_HEAD=0`` turns it off."""
    if isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward and "forward" not in vars(head):
        head.forward = types.MethodType(_padded_forward, head)


def softcapped_head_logits(head: nn.Module, hidden: torch.Tensor, softcap: nn.Module) -> torch.Tensor:
    """``softcap(head(hidden).float())`` for a ``tanh(x / cap) * cap`` softcap module holding ``softcap.softcap``. Under
    ``HALO_HEAD_FUSED_SOFTCAP`` a head on the padded matmuls runs :class:`_PaddedSoftcapHeadLinear`, bit for bit the
    same logits and hidden-state gradient."""
    if (
        env_flag("HALO_HEAD_FUSED_SOFTCAP", True)
        and getattr(head.forward, "__func__", None) is _padded_forward
        and _pads(head, hidden)
    ):
        cap = float(softcap.softcap)
        return _PaddedSoftcapHeadLinear.apply(hidden, _padded_weight(head), head.weight.shape[0], cap)
    return softcap(head(hidden).float())


def _gradient_scale(loss: torch.Tensor, denominator: torch.Tensor | float) -> torch.Tensor:
    """The gradient ``loss_sum / denominator`` hands its numerator, by autograd's own DivBackward0 on a 0-d stand-in."""
    stand_in = torch.zeros((), dtype=loss.dtype, device=loss.device, requires_grad=True)
    with torch.enable_grad():
        (scale,) = torch.autograd.grad(stand_in / denominator, stand_in)
    return scale.contiguous()


def _fused_chunk_loss(
    hidden: torch.Tensor,
    padded_weight: torch.Tensor,
    columns: int,
    cap: float,
    targets: torch.Tensor,
    denominator: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(cross_entropy(logits, targets, sum) / denominator, its hidden-state gradient, logits.argmax(-1))`` for the
    softcapped padded head's ``logits``, without autograd: the softcap kernel gives the logits and their argmax, aten's
    ``log_softmax`` and ``nll_loss`` the loss, and one kernel the bf16 gradient of nll, log_softmax and softcap."""
    with torch.no_grad():
        plane = torch.mm(hidden.reshape(-1, hidden.shape[-1]), padded_weight.t())
        if env_flag("HALO_FUSED_CE_HEAD", True):
            return _fused_ce_chunk_loss(hidden, plane, padded_weight, columns, cap, targets, denominator)
        logits, predicted = softcap_forward(plane, columns, cap, argmax=True)
        logp = torch.log_softmax(logits, dim=-1)
        del logits
        loss = F.nll_loss(logp, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denominator
        scale = _gradient_scale(loss, denominator)
        rows = plane.shape[0]
        grad_hidden = torch.empty(rows, padded_weight.shape[1], dtype=hidden.dtype, device=hidden.device)
        chunk = torch.empty(
            min(rows, _BACKWARD_CHUNK_ROWS), padded_weight.shape[0], dtype=padded_weight.dtype, device=hidden.device
        )
        for start in range(0, rows, _BACKWARD_CHUNK_ROWS):
            stop = min(start + _BACKWARD_CHUNK_ROWS, rows)
            part = chunk[: stop - start]
            softcap_loss_backward(
                plane[start:stop], logp[start:stop], targets[start:stop], scale, cap, LABEL_IGNORE_INDEX, part
            )
            torch.mm(part, padded_weight, out=grad_hidden[start:stop])
    return loss, grad_hidden.view_as(hidden), predicted


def _fused_ce_chunk_loss(hidden, plane, padded_weight, columns, cap, targets, denominator):
    """:func:`_fused_chunk_loss` with ``HALO_FUSED_CE_HEAD``: no fp32 logits or log-probability plane. The kernels
    return each row's log-probability at its target; ``nll_loss`` over those (one column, target 0 for a graded row)
    sums them in aten's order, so the loss is the one the full planes give."""
    top, log_sum, predicted, logp_target = row_statistics(plane, targets, columns, cap, LABEL_IGNORE_INDEX)
    graded = targets != LABEL_IGNORE_INDEX
    picked = torch.where(graded, 0, LABEL_IGNORE_INDEX)
    loss = F.nll_loss(logp_target.unsqueeze(1), picked, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denominator
    scale = _gradient_scale(loss, denominator)
    rows = plane.shape[0]
    grad_hidden = torch.empty(rows, padded_weight.shape[1], dtype=hidden.dtype, device=hidden.device)
    chunk = torch.empty(
        min(rows, _BACKWARD_CHUNK_ROWS), padded_weight.shape[0], dtype=padded_weight.dtype, device=hidden.device
    )
    for start in range(0, rows, _BACKWARD_CHUNK_ROWS):
        stop = min(start + _BACKWARD_CHUNK_ROWS, rows)
        part = chunk[: stop - start]
        loss_gradient(
            plane[start:stop],
            targets[start:stop],
            scale,
            top[start:stop],
            log_sum[start:stop],
            columns,
            cap,
            LABEL_IGNORE_INDEX,
            part,
        )
        torch.mm(part, padded_weight, out=grad_hidden[start:stop])
    return loss, grad_hidden.view_as(hidden), predicted


def fused_head_chunk_loss(head: nn.Module, softcap: nn.Module):
    """Under ``HALO_HEAD_FUSED_LOSS`` (on by default; ``0`` turns it off; set explicitly it needs ``HALO_HEAD_FUSED_SOFTCAP``, on by default), a function ``(hidden, targets,
    denominator) -> (loss, grad_hidden, predicted)`` scoring one chunk as :func:`_fused_chunk_loss` does, bit for bit
    the chunk's cross-entropy over :func:`softcapped_head_logits`, its autograd gradient and its argmax; it returns
    ``None`` for rows the padded head does not take. ``None`` when the switch is off or the head is not padded."""
    if not env_flag("HALO_HEAD_FUSED_LOSS", True):
        return None
    if not env_flag("HALO_HEAD_FUSED_SOFTCAP", True):
        if "HALO_HEAD_FUSED_LOSS" not in os.environ:
            return None
        raise ValueError("HALO_HEAD_FUSED_LOSS fuses the loss onto HALO_HEAD_FUSED_SOFTCAP's kernels: set it too.")
    if getattr(head.forward, "__func__", None) is not _padded_forward:
        return None

    def score(hidden: torch.Tensor, targets: torch.Tensor, denominator: torch.Tensor | float):
        if not _pads(head, hidden):
            return None
        columns, cap = head.weight.shape[0], float(softcap.softcap)
        return _fused_chunk_loss(hidden, _padded_weight(head), columns, cap, targets, denominator)

    return score
