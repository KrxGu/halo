"""The output head's logit softcap ``tanh(plane.float() / cap) * cap`` and its gradient, one Triton kernel per
direction in place of eager's seven passes over each ``[rows, vocabulary]`` chunk, bit for bit as PyTorch's CUDA ops:
a divide by a Python scalar multiplies by its fp32 reciprocal, ``tanh_backward`` is ``grad * fma(-y, y, 1)``. Triton
flushes subnormals and may contract, so on CUDA each step is explicit PTX (``mul.rn``, ``fma.rn``) and libdevice
``tanh``; the interpreter (``EXACT=False``) has neither and runs the same steps in plain fp32.

With the loss fused (:func:`softcap_loss_backward`), the backward also stands in for ``nll_loss`` and ``log_softmax``
backward: a row's nll gradient is ``-scale`` at its target alone (0 for an ignored row), so its row sum is exact in
any order, and each element is ``grad - exp(logp) * sum`` as PyTorch's ``LogSoftMaxBackwardEpilogue`` (libdevice
``expf``; ``fma`` as nvcc contracts it). The forward can emit per-tile argmax partials for the row argmax."""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

# Columns per program: fp32 stores of 16 bytes per thread at 4 warps.
_BLOCK = 1024
_FP32_MIN_NORMAL = tl.constexpr(1.1754943508222875e-38)


@triton.jit
def _mul(a, b, EXACT: tl.constexpr):
    if EXACT:
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )
    else:
        return a * b


@triton.jit
def _one_minus_square(t, FMA: tl.constexpr, EXACT: tl.constexpr):
    """``1 - t * t``: one rounding (fma) or two (mul then sub)."""
    if EXACT:
        if FMA:
            return tl.inline_asm_elementwise(
                "fma.rn.f32 $0, $1, $2, 0f3F800000;", "=r,r,r", [-t, t], dtype=tl.float32, is_pure=True, pack=1
            )
        else:
            return tl.inline_asm_elementwise(
                "{ .reg .f32 sq; mul.rn.f32 sq, $1, $1; sub.rn.f32 $0, 0f3F800000, sq; }",
                "=r,r",
                [t],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
    else:
        return 1.0 - t * t


@triton.jit
def _tanh(y, EXACT: tl.constexpr):
    if EXACT:
        # libdevice runs flush-to-zero; CUDA's tanhf returns a subnormal argument unchanged.
        return tl.where(tl.abs(y) < _FP32_MIN_NORMAL, y, tl.extra.cuda.libdevice.tanh(y))
    else:
        e = tl.exp(-2.0 * tl.abs(y))
        t = (1.0 - e) / (1.0 + e)
        return tl.where(y < 0, -t, t)


@triton.jit
def _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    x = tl.load(plane_ptr + row * plane_stride + cols, mask=inside, other=0.0).to(tl.float32)
    return _tanh(_mul(x, tl.full([BLOCK], inv_cap, tl.float32), EXACT), EXACT)


@triton.jit
def _exp(x, EXACT: tl.constexpr):
    if EXACT:
        return tl.extra.cuda.libdevice.exp(x)
    else:
        return tl.exp(x)


@triton.jit
def _fwd_kernel(
    plane_ptr,
    out_ptr,
    max_ptr,
    index_ptr,
    columns,
    plane_stride,
    inv_cap,
    cap,
    BLOCK: tl.constexpr,
    ARGMAX: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    inside = cols < columns
    t = _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK, EXACT)
    y = _mul(t, tl.full([BLOCK], cap, tl.float32), EXACT)
    tl.store(out_ptr + row * columns + cols, y, mask=inside)
    if ARGMAX:
        # This tile's largest logit and its first column; a NaN (the first one) wins, as in torch.argmax.
        nan = (y != y) & inside
        first_nan = tl.min(tl.where(nan, cols, 2147483647), axis=0)
        ordered = tl.where(inside & ~nan, y, float("-inf"))
        top = tl.max(ordered, axis=0)
        first_top = tl.min(tl.where(inside & (ordered == top), cols, 2147483647), axis=0)
        has_nan = first_nan < 2147483647
        slot = row * tl.num_programs(1) + tile
        tl.store(max_ptr + slot, tl.where(has_nan, float("nan"), top))
        tl.store(index_ptr + slot, tl.where(has_nan, first_nan, first_top))


@triton.jit
def _bwd_kernel(
    plane_ptr,
    grad_ptr,
    out_ptr,
    columns,
    padded,
    plane_stride,
    out_stride,
    inv_cap,
    cap,
    BLOCK: tl.constexpr,
    FMA: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = cols < columns
    t = _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK, EXACT)
    grad = tl.load(grad_ptr + row * columns + cols, mask=inside, other=0.0)
    grad = _softcap_grad(grad, t, inside, inv_cap, cap, BLOCK, FMA, EXACT)
    tl.store(out_ptr + row * out_stride + cols, grad.to(out_ptr.dtype.element_ty), mask=cols < padded)


@triton.jit
def _softcap_grad(grad, t, inside, inv_cap, cap, BLOCK: tl.constexpr, FMA: tl.constexpr, EXACT: tl.constexpr):
    # Autograd's order: MulBackward0 (grad * cap), TanhBackward0 (* (1 - t^2)), DivBackward0 (* fp32(1 / cap)).
    grad = _mul(grad, tl.full([BLOCK], cap, tl.float32), EXACT)
    grad = _mul(grad, _one_minus_square(t, FMA, EXACT), EXACT)
    grad = _mul(grad, tl.full([BLOCK], inv_cap, tl.float32), EXACT)
    return tl.where(inside, grad, 0.0)


@triton.jit
def _minus_product(grad, e, total, FMA: tl.constexpr, EXACT: tl.constexpr):
    """``grad - e * total``: one rounding (fma) or two (mul then sub)."""
    if EXACT:
        if FMA:
            return tl.inline_asm_elementwise(
                "fma.rn.f32 $0, $1, $2, $3;", "=r,r,r,r", [-e, total, grad], dtype=tl.float32, is_pure=True, pack=1
            )
        else:
            return tl.inline_asm_elementwise(
                "{ .reg .f32 p; mul.rn.f32 p, $2, $3; sub.rn.f32 $0, $1, p; }",
                "=r,r,r,r",
                [grad, e, total],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
    else:
        return grad - e * total


@triton.jit
def _loss_bwd_kernel(
    plane_ptr,
    logp_ptr,
    targets_ptr,
    scale_ptr,
    out_ptr,
    columns,
    padded,
    plane_stride,
    out_stride,
    inv_cap,
    cap,
    ignore_index,
    BLOCK: tl.constexpr,
    FMA: tl.constexpr,
    LOG_SOFTMAX_FMA: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = cols < columns
    t = _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK, EXACT)
    target = tl.load(targets_ptr + row)
    graded = target != ignore_index
    # nll_loss backward (sum): -grad_output at the target of a graded row, else 0; that one value is the row's sum.
    nll = -tl.load(scale_ptr)
    total = tl.where(graded & (cols == cols), nll, 0.0)
    grad = tl.where(graded & (cols == target), nll, 0.0)
    logp = tl.load(logp_ptr + row * columns + cols, mask=inside, other=0.0)
    grad = _minus_product(grad, _exp(logp, EXACT), total, LOG_SOFTMAX_FMA, EXACT)
    grad = _softcap_grad(grad, t, inside, inv_cap, cap, BLOCK, FMA, EXACT)
    tl.store(out_ptr + row * out_stride + cols, grad.to(out_ptr.dtype.element_ty), mask=cols < padded)


def _inverse(cap: float) -> float:
    """``fp32(1) / fp32(cap)`` as PyTorch takes the reciprocal of a scalar divisor."""
    return float(np.float32(1.0) / np.float32(cap))


def _grid(rows: int, width: int) -> tuple[int, int]:
    return rows, triton.cdiv(width, _BLOCK)


def softcap_forward(plane: torch.Tensor, columns: int, cap: float, *, argmax: bool = False):
    """``torch.tanh(plane[:, :columns].float() / cap) * cap`` as a contiguous fp32 ``[rows, columns]``; ``plane`` is
    ``[rows, padded]`` with unit column stride. ``argmax`` also returns the logits' ``argmax(dim=-1)`` (first index of
    the largest, or of the first NaN), from one partial per tile of the kernel."""
    rows = plane.shape[0]
    out = torch.empty(rows, columns, dtype=torch.float32, device=plane.device)
    grid = _grid(rows, columns)
    tops = torch.empty(grid if argmax else (0,), dtype=torch.float32, device=plane.device)
    firsts = torch.empty(grid if argmax else (0,), dtype=torch.int32, device=plane.device)
    if out.numel():
        _fwd_kernel[grid](
            plane,
            out,
            tops,
            firsts,
            columns,
            plane.stride(0),
            _inverse(cap),
            float(cap),
            BLOCK=_BLOCK,
            ARGMAX=argmax,
            EXACT=plane.is_cuda,
        )
    if not argmax:
        return out
    if not out.numel():
        return out, torch.zeros(rows, dtype=torch.long, device=plane.device)
    # Tiles are in column order, so the first tile holding the row's top (argmax's first-index rule) holds its argmax.
    return out, firsts.gather(1, tops.argmax(dim=1, keepdim=True)).squeeze(1).long()


def softcap_backward(
    plane: torch.Tensor, grad: torch.Tensor, cap: float, out: torch.Tensor, *, fma: bool = True
) -> None:
    """Writes into ``out`` ``[rows, padded]`` the bf16 gradient of ``plane[:, :columns]`` through the softcap, for the
    fp32 gradient ``grad`` (contiguous ``[rows, columns]``) of its output, and zeros in the padding columns."""
    rows, columns = grad.shape
    if rows:
        _bwd_kernel[_grid(rows, out.shape[1])](
            plane,
            grad,
            out,
            columns,
            out.shape[1],
            plane.stride(0),
            out.stride(0),
            _inverse(cap),
            float(cap),
            BLOCK=_BLOCK,
            FMA=fma,
            EXACT=plane.is_cuda,
        )


def softcap_loss_backward(
    plane: torch.Tensor,
    logp: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    cap: float,
    ignore_index: int,
    out: torch.Tensor,
    *,
    fma: bool = True,
    log_softmax_fma: bool = True,
) -> None:
    """Writes into ``out`` ``[rows, padded]`` the bf16 gradient of ``plane[:, :columns]`` for the loss
    ``nll_loss(log_softmax(softcap(plane)), targets, reduction="sum")`` whose gradient is ``scale`` (a 0-d fp32
    tensor), from ``logp`` (contiguous ``[rows, columns]``) that ``log_softmax`` returned; zeros in the padding."""
    rows, columns = logp.shape
    if rows:
        _loss_bwd_kernel[_grid(rows, out.shape[1])](
            plane,
            logp,
            targets,
            scale,
            out,
            columns,
            out.shape[1],
            plane.stride(0),
            out.stride(0),
            _inverse(cap),
            float(cap),
            ignore_index,
            BLOCK=_BLOCK,
            FMA=fma,
            LOG_SOFTMAX_FMA=log_softmax_fma,
            EXACT=plane.is_cuda,
        )
