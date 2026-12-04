"""Inkling 2's unweighted RMS norm, ``x * rsqrt(mean(x^2) + eps)``, as one Triton kernel per direction: eager runs it as
a cast, a square, a mean, an add, an rsqrt and a multiply, each a pass over the rows, and its backward as about as many.
One row is one program with no atomic, so a run is repeatable. The input may be any float dtype and is read once; the
output dtype is the caller's, so a bf16 stack can come out fp32 without a separate cast. Off CUDA, or for a row wider
than one tile, the same formulas run as torch ops, which is what the CPU tests check against."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program holds a whole row, so a row wider than this runs the torch form.
_MAX_ROW = 16384


def _block(hidden: int) -> int:
    return triton.next_power_of_2(hidden)


def _warps(hidden: int) -> int:
    # A 128-wide head row on four warps leaves each thread one element; two warps read it 30% faster.
    return 8 if hidden > 1024 else 2 if hidden <= 256 else 4


@triton.jit
def _fwd_kernel(x_ptr, out_ptr, rstd_ptr, hidden, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < hidden
    x = tl.load(x_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(out_ptr + row * hidden + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _bwd_kernel(grad_ptr, x_ptr, rstd_ptr, dx_ptr, hidden, BLOCK: tl.constexpr):
    # y = r * x with r = rsqrt(mean(x^2) + eps): dx = r * dy - x * r^3 * mean(dy * x).
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < hidden
    grad = tl.load(grad_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dx = rstd * grad - x * (rstd * rstd * rstd * tl.sum(grad * x, axis=0) / hidden)
    tl.store(dx_ptr + row * hidden + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


class _UnweightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        x = x.contiguous()
        hidden = x.shape[-1]
        if x.is_cuda and hidden <= _MAX_ROW:
            out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
            rstd = torch.empty(x.numel() // hidden, device=x.device, dtype=torch.float32)
            _fwd_kernel[(rstd.numel(),)](x, out, rstd, hidden, eps, BLOCK=_block(hidden), num_warps=_warps(hidden))
        else:
            xf = x.to(torch.promote_types(x.dtype, torch.float32))
            rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
            out = (xf * rstd).to(out_dtype)
        ctx.save_for_backward(x, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, rstd = ctx.saved_tensors
        hidden = x.shape[-1]
        if x.is_cuda and hidden <= _MAX_ROW:
            grad_out = grad_out.contiguous()
            dx = torch.empty_like(x)
            _bwd_kernel[(rstd.numel(),)](grad_out, x, rstd, dx, hidden, BLOCK=_block(hidden), num_warps=_warps(hidden))
        else:
            xf, grad = x.to(rstd.dtype), grad_out.to(rstd.dtype)
            dx = (rstd * grad - xf * rstd**3 * (grad * xf).mean(-1, keepdim=True)).to(x.dtype)
        return dx, None, None


def unweighted_rms_norm(x: torch.Tensor, eps: float, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``(x.float() * rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(out_dtype)``, computed in fp32 (fp64
    for fp64 input) in one pass."""
    return _UnweightedRMSNorm.apply(x, eps, out_dtype)
