"""bf16 -> fp32 upcasts as one wide-vector Triton copy (``HALO_FAST_UPCAST``): aten's downcast has a vectorized kernel,
its upcast takes the generic casting copy at a third of the bandwidth on a B300. An upcast is exact, so every result
equals ``x.to(torch.float32)`` bit for bit, in ``x``'s layout; a tensor the kernel does not take runs the aten cast."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit
def _upcast_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    """bf16's bits are fp32's top half, so the shift is the cast, subnormals and NaN payloads kept, on any backend."""
    start = tl.program_id(0).to(tl.int64) * BLOCK
    at = tl.arange(0, BLOCK)
    live = at < total - start
    bits = tl.load(x_ptr + start + at, mask=live, other=0).to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(out_ptr + start + at, (bits << 16).to(tl.int32, bitcast=True), mask=live)


def _dense(t: torch.Tensor) -> bool:
    """Whether ``t``'s elements fill its span of storage once each, in some order of its axes."""
    order = sorted(range(t.dim()), key=lambda axis: -t.stride(axis))
    return t.permute(order).is_contiguous()


def upcast_to(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``x.to(dtype)``; a bf16 -> fp32 cast of a dense ``x`` walks its storage in the kernel, so the layout is kept."""
    if x.dtype != torch.bfloat16 or dtype != torch.float32 or not x.numel() or not _dense(x):
        return x.to(dtype)
    out = torch.empty_like(x, dtype=torch.float32)  # preserve_format: a dense x's strides, as aten's cast gives
    if out.stride() != x.stride():
        return x.to(dtype)
    _upcast_kernel[(triton.cdiv(x.numel(), _BLOCK),)](
        x.view(torch.int16), out.view(torch.int32), x.numel(), BLOCK=_BLOCK, num_warps=8
    )
    return out


class _CastDown(torch.autograd.Function):
    """``x.to(dtype)`` whose backward upcasts the gradient through the kernel."""

    @staticmethod
    def forward(ctx, x, dtype):
        ctx.in_dtype = x.dtype
        return x.to(dtype)

    @staticmethod
    def backward(ctx, grad):
        return upcast_to(grad, ctx.in_dtype), None


class _CastUp(torch.autograd.Function):
    """``x.float()`` through the kernel; its backward is aten's (vectorized) downcast."""

    @staticmethod
    def forward(ctx, x):
        ctx.in_dtype = x.dtype
        return upcast_to(x, torch.float32)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.in_dtype)


def cast_down(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``x.to(dtype)``, its gradient upcast through the kernel."""
    if x.dtype == dtype:
        return x
    return _CastDown.apply(x, dtype)


def cast_up(x: torch.Tensor) -> torch.Tensor:
    """``x.float()``, through the kernel."""
    if x.dtype == torch.float32:
        return x
    return _CastUp.apply(x)
