"""bf16 -> fp32 upcasts as one wide-vector Triton copy (``HALO_FAST_UPCAST``): aten's downcast has a vectorized kernel,
its upcast takes the generic casting copy at a third of the bandwidth on a B300. An upcast is exact, so every result
equals ``x.to(torch.float32)`` bit for bit, in ``x``'s layout; a tensor the kernel does not take runs the aten cast."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.grad_slot import GradSlot

_BLOCK = 4096


@triton.jit
def store_or_add(ptr, at, value, mask, ACC: tl.constexpr, EXACT: tl.constexpr):
    """Store ``value``, or with ``ACC`` add it to what ``ptr`` holds (fp32): on CUDA one ``add.rn.f32`` that no FMA
    contraction or subnormal flush touches, as aten's add; the interpreter (``EXACT=False``) adds in numpy."""
    if ACC:
        old = tl.load(ptr + at, mask=mask, other=0.0)
        if EXACT:
            value = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;", "=r,r,r", [old, value.to(tl.float32)], dtype=tl.float32, is_pure=True, pack=1
            )
        else:
            value = old + value.to(tl.float32)
    tl.store(ptr + at, value.to(ptr.dtype.element_ty), mask=mask)


@triton.jit
def _upcast_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    """bf16's bits are fp32's top half, so the shift is the cast, subnormals and NaN payloads kept, on any backend."""
    start = tl.program_id(0).to(tl.int64) * BLOCK
    at = tl.arange(0, BLOCK)
    live = at < total - start
    bits = tl.load(x_ptr + start + at, mask=live, other=0).to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(out_ptr + start + at, (bits << 16).to(tl.int32, bitcast=True), mask=live)


@triton.jit
def _upcast_into_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr, ACC: tl.constexpr, EXACT: tl.constexpr):
    """``_upcast_kernel`` into an fp32 buffer, stored or (``ACC``) added."""
    start = tl.program_id(0).to(tl.int64) * BLOCK
    at = tl.arange(0, BLOCK)
    live = at < total - start
    bits = tl.load(x_ptr + start + at, mask=live, other=0).to(tl.uint16, bitcast=True).to(tl.uint32)
    store_or_add(out_ptr + start, at, (bits << 16).to(tl.float32, bitcast=True), live, ACC, EXACT)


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


def _upcast_into(slot: GradSlot, grad: torch.Tensor) -> torch.Tensor | None:
    """``grad.float()`` written into (first) or added to ``slot``'s fp32 buffer; :meth:`GradSlot.settle`'s result."""
    grad = grad.contiguous()
    first = slot.buffer is None
    buffer = torch.empty(grad.shape, device=grad.device, dtype=torch.float32) if first else slot.buffer
    _upcast_into_kernel[(triton.cdiv(grad.numel(), _BLOCK),)](
        grad.view(torch.int16), buffer, grad.numel(), BLOCK=_BLOCK, ACC=not first, EXACT=grad.is_cuda, num_warps=8
    )
    return slot.settle(buffer)


class _CastDown(torch.autograd.Function):
    """``x.to(dtype)`` whose backward upcasts the gradient through the kernel; with a slot (a bf16 cast of fp32 ``x``),
    into the slot's buffer."""

    @staticmethod
    def forward(ctx, x, dtype, slot):
        ctx.in_dtype = x.dtype
        ctx.slot = slot.join() if slot is not None and ctx.needs_input_grad[0] else None
        return x.to(dtype)

    @staticmethod
    def backward(ctx, grad):
        if ctx.slot is not None:
            return _upcast_into(ctx.slot, grad), None, None
        return upcast_to(grad, ctx.in_dtype), None, None


class _CastUp(torch.autograd.Function):
    """``x.float()`` through the kernel; its backward is aten's (vectorized) downcast."""

    @staticmethod
    def forward(ctx, x):
        ctx.in_dtype = x.dtype
        return upcast_to(x, torch.float32)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.in_dtype)


def cast_down(x: torch.Tensor, dtype: torch.dtype, slot: GradSlot | None = None) -> torch.Tensor:
    """``x.to(dtype)``, its gradient upcast through the kernel; a ``slot`` is taken only by a bf16 cast of fp32."""
    if x.dtype == dtype:
        return x
    if not (x.dtype == torch.float32 and dtype == torch.bfloat16):
        slot = None
    return _CastDown.apply(x, dtype, slot)


def cast_up(x: torch.Tensor) -> torch.Tensor:
    """``x.float()``, through the kernel."""
    if x.dtype == torch.float32:
        return x
    return _CastUp.apply(x)
