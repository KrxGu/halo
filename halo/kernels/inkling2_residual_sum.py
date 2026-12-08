"""Inkling-2-Mini's residual sums, ``(a.float() + b.float()).to(dtype)``, as one Triton pass: the operands are read at
their own dtypes and added in fp32, so neither upcast is written out, and an fp32 sum that is cast down is not written
either. The result equals the eager expression bit for bit; so do the gradients, each cast once to its operand's dtype."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fused_flag import uses_fast_upcast
from halo.kernels.upcast import upcast_to

_BLOCK = 1024


@triton.jit
def _sum_kernel(a_ptr, b_ptr, out_ptr, total, BLOCK: tl.constexpr, BF16: tl.constexpr):
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = at < total
    a = tl.load(a_ptr + at, mask=live, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + at, mask=live, other=0.0).to(tl.float32)
    value = a + b
    if BF16:  # round to nearest even on the bits, as torch does, the same on a GPU and in Triton's interpreter
        bits = value.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        rounded = tl.where(value != value, 0x7FC0, rounded)
        tl.store(out_ptr + at, rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=live)
    else:
        tl.store(out_ptr + at, value.to(out_ptr.dtype.element_ty), mask=live)


class _ResidualSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, dtype):
        ctx.dtypes = (a.dtype, b.dtype)
        out = torch.empty_like(a, dtype=dtype)  # a's layout, as eager gives it: the three share their strides
        _sum_kernel[(triton.cdiv(a.numel(), _BLOCK),)](
            a, b, out, a.numel(), BLOCK=_BLOCK, BF16=dtype == torch.bfloat16, num_warps=4
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        a_dtype, b_dtype = ctx.dtypes
        cast = upcast_to if uses_fast_upcast() else torch.Tensor.to
        grad_a = cast(grad, a_dtype)
        return grad_a, grad_a if b_dtype == a_dtype else cast(grad, b_dtype), None


def _dense(t: torch.Tensor) -> bool:
    """Whether ``t``'s elements fill its span of storage once each, in some order of its axes."""
    order = sorted(range(t.dim()), key=lambda axis: -t.stride(axis))
    return t.permute(order).is_contiguous()


def residual_sum(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``(a.float() + b.float()).to(dtype)``, in its layout too. The kernel runs on two dense tensors of one shape and
    one layout, walking their storage; any other pair takes the eager expression."""
    if a.shape != b.shape or a.stride() != b.stride() or a.device != b.device or not a.numel() or not _dense(a):
        return (a.float() + b.float()).to(dtype)
    return _ResidualSum.apply(a, b, dtype)
