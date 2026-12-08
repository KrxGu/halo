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

from halo.kernels.fused_flag import uses_lean_value_norm

# One program holds a whole row, so a row wider than this runs the torch form.
_MAX_ROW = 16384


def _block(hidden: int) -> int:
    return triton.next_power_of_2(hidden)


def _warps(hidden: int) -> int:
    # A 128-wide head row on four warps leaves each thread one element; two warps read it 30% faster.
    return 8 if hidden > 1024 else 2 if hidden <= 256 else 4


def _addressed(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """``(t, (heads, length, batch, token, head strides))``: where row ``(batch, token, head)`` of ``t`` starts. Under the
    lean-value-norm switch a 4-D ``[B, L, H, D]`` with unit last stride is read in place (a transposed ``[B, H, L, D]``
    needs no copy); anything else is made contiguous, one head of rows ``D`` apart."""
    if not (uses_lean_value_norm() and t.dim() == 4 and t.stride(-1) == 1):
        t = t.contiguous()
    if t.dim() == 4:
        return t, (t.shape[2], t.shape[1], *t.stride()[:3])
    return t, (1, max(t.numel() // t.shape[-1], 1), 0, t.shape[-1], 0)


@triton.jit
def _row_at(row, heads, length, s_batch, s_token, s_head):
    token = row // heads
    batch = token // length
    return batch * s_batch + (token - batch * length) * s_token + (row - token * heads) * s_head


@triton.jit
def _fwd_kernel(
    x_ptr, out_ptr, rstd_ptr, hidden, eps, heads, length, x_b, x_t, x_h, out_b, out_t, out_h, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < hidden
    x = tl.load(
        x_ptr + _row_at(row, heads, length, x_b, x_t, x_h) + cols, mask=in_col, other=0.0
    ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(
        out_ptr + _row_at(row, heads, length, out_b, out_t, out_h) + cols,
        (x * rstd).to(out_ptr.dtype.element_ty),
        mask=in_col,
    )


@triton.jit
def _bwd_kernel(
    grad_ptr, x_ptr, rstd_ptr, dx_ptr, hidden, heads, length, g_b, g_t, g_h, x_b, x_t, x_h, dx_b, dx_t, dx_h,
    BLOCK: tl.constexpr,
):  # fmt: skip
    # y = r * x with r = rsqrt(mean(x^2) + eps): dx = r * dy - x * r^3 * mean(dy * x).
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_col = cols < hidden
    grad = tl.load(
        grad_ptr + _row_at(row, heads, length, g_b, g_t, g_h) + cols, mask=in_col, other=0.0
    ).to(tl.float32)
    x = tl.load(
        x_ptr + _row_at(row, heads, length, x_b, x_t, x_h) + cols, mask=in_col, other=0.0
    ).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    dx = rstd * grad - x * (rstd * rstd * rstd * tl.sum(grad * x, axis=0) / hidden)
    tl.store(
        dx_ptr + _row_at(row, heads, length, dx_b, dx_t, dx_h) + cols,
        dx.to(dx_ptr.dtype.element_ty),
        mask=in_col,
    )


class _UnweightedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        x, x_at = _addressed(x)
        hidden = x.shape[-1]
        if x.is_cuda and hidden <= _MAX_ROW:
            if uses_lean_value_norm() and x.dim() == 4:
                # Heads first in memory: the caller's transpose to [B, H, L, D] is then contiguous.
                out = torch.empty(x.shape[0], x.shape[2], x.shape[1], hidden, device=x.device, dtype=out_dtype)
                out = out.transpose(1, 2)
            else:
                out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
            out, out_at = _addressed(out)
            rstd = torch.empty(x.numel() // hidden, device=x.device, dtype=torch.float32)
            _fwd_kernel[(rstd.numel(),)](
                x, out, rstd, hidden, eps, x_at[0], x_at[1], *x_at[2:], *out_at[2:], BLOCK=_block(hidden),
                num_warps=_warps(hidden),
            )  # fmt: skip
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
            grad_out, g_at = _addressed(grad_out)
            x, x_at = _addressed(x)
            dx, dx_at = _addressed(torch.empty(x.shape, device=x.device, dtype=x.dtype))
            _bwd_kernel[(rstd.numel(),)](
                grad_out, x, rstd, dx, hidden, g_at[0], g_at[1], *g_at[2:], *x_at[2:], *dx_at[2:],
                BLOCK=_block(hidden), num_warps=_warps(hidden),
            )  # fmt: skip
        else:
            xf, grad = x.to(rstd.dtype), grad_out.to(rstd.dtype)
            dx = (rstd * grad - xf * rstd**3 * (grad * xf).mean(-1, keepdim=True)).to(x.dtype)
        return dx, None, None


def unweighted_rms_norm(x: torch.Tensor, eps: float, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``(x.float() * rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(out_dtype)``, computed in fp32 (fp64
    for fp64 input) in one pass."""
    return _UnweightedRMSNorm.apply(x, eps, out_dtype)
