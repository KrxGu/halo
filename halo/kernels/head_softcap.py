"""The output head's logit softcap ``tanh(plane.float() / cap) * cap`` and its gradient, one Triton kernel per
direction in place of eager's seven passes over each ``[rows, vocabulary]`` chunk, bit for bit as PyTorch's CUDA ops:
a divide by a Python scalar multiplies by its fp32 reciprocal, ``tanh_backward`` is ``grad * fma(-y, y, 1)``. Triton
flushes subnormals and may contract, so on CUDA each step is explicit PTX (``mul.rn``, ``fma.rn``) and libdevice
``tanh``; the interpreter (``EXACT=False``) has neither and runs the same steps in plain fp32."""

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
def _fwd_kernel(plane_ptr, out_ptr, columns, plane_stride, inv_cap, cap, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = cols < columns
    t = _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK, EXACT)
    tl.store(out_ptr + row * columns + cols, _mul(t, tl.full([BLOCK], cap, tl.float32), EXACT), mask=inside)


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
    # Autograd's order: MulBackward0 (grad * cap), TanhBackward0 (* (1 - t^2)), DivBackward0 (* fp32(1 / cap)).
    grad = _mul(grad, tl.full([BLOCK], cap, tl.float32), EXACT)
    grad = _mul(grad, _one_minus_square(t, FMA, EXACT), EXACT)
    grad = _mul(grad, tl.full([BLOCK], inv_cap, tl.float32), EXACT)
    grad = tl.where(inside, grad, 0.0)
    tl.store(out_ptr + row * out_stride + cols, grad.to(out_ptr.dtype.element_ty), mask=cols < padded)


def _inverse(cap: float) -> float:
    """``fp32(1) / fp32(cap)`` as PyTorch takes the reciprocal of a scalar divisor."""
    return float(np.float32(1.0) / np.float32(cap))


def _grid(rows: int, width: int) -> tuple[int, int]:
    return rows, triton.cdiv(width, _BLOCK)


def softcap_forward(plane: torch.Tensor, columns: int, cap: float) -> torch.Tensor:
    """``torch.tanh(plane[:, :columns].float() / cap) * cap`` as a contiguous fp32 ``[rows, columns]``; ``plane`` is
    ``[rows, padded]`` with unit column stride."""
    rows = plane.shape[0]
    out = torch.empty(rows, columns, dtype=torch.float32, device=plane.device)
    if out.numel():
        _fwd_kernel[_grid(rows, columns)](
            plane, out, columns, plane.stride(0), _inverse(cap), float(cap), BLOCK=_BLOCK, EXACT=plane.is_cuda
        )
    return out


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
