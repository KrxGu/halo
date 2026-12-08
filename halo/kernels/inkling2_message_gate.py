"""Inkling-2-Mini's gates, each one Triton kernel pair: the message gate's ``down_proj`` input (hidden state and
message, each RMS-normalized at fp32 and joined) and its mix ``(1 - tanh(forget)) * hidden + tanh(gain) * message``,
and the attention output's ``attention * sigmoid(gate)``. Inputs may be any float dtype; one row or block of elements
is one program, with no atomic. The hidden state and the message are read at their own row stride, so a message that is
one slice of the four-message stack needs no copy (with ``HALO_INKLING2_LEAN_COPIES`` off, they are copied to rows)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_flag import uses_lean_copies
from halo.kernels.softcapped_swiglu import tanh

_ELEMENTS = 4096  # elements per elementwise program


def _row_launch(width: int) -> dict:
    return {"BLOCK": triton.next_power_of_2(width), "num_warps": 8 if width > 1024 else 4}


def _as_rows(x: torch.Tensor, width: int) -> torch.Tensor:
    """``x`` as ``[rows, width]`` with a unit column stride: a view where the leading dimensions merge (any row
    stride), else a copy. With the lean-copies switch off, always the contiguous rows."""
    if not uses_lean_copies():
        return x.contiguous().reshape(-1, width)
    rows = x.reshape(-1, width)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


@triton.jit
def _pair(a_ptr, b_ptr, row, side, cols, hidden, a_stride, b_stride):
    """The row's hidden state (``side`` 0) or message (``side`` 1), fp32."""
    ok = cols < hidden
    x = tl.load(a_ptr + row * a_stride + cols, mask=ok & (side == 0), other=0.0).to(tl.float32)
    return x + tl.load(b_ptr + row * b_stride + cols, mask=ok & (side == 1), other=0.0).to(tl.float32)


@triton.jit
def _norm_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, rstd_ptr, hidden, hidden_stride, message_stride, eps, BLOCK: tl.constexpr
):
    row, side = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    x = _pair(hidden_ptr, message_ptr, row, side, cols, hidden, hidden_stride, message_stride)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row * 2 + side, rstd)
    tl.store(
        out_ptr + row * 2 * hidden + side * hidden + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=cols < hidden
    )


@triton.jit
def _norm_bwd_kernel(
    grad_ptr, hidden_ptr, message_ptr, rstd_ptr, dh_ptr, dm_ptr, hidden, hidden_stride, message_stride,
    BLOCK: tl.constexpr,
):  # fmt: skip
    row, side = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    ok = cols < hidden
    x = _pair(hidden_ptr, message_ptr, row, side, cols, hidden, hidden_stride, message_stride)
    grad = tl.load(grad_ptr + row * 2 * hidden + side * hidden + cols, mask=ok, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row * 2 + side)
    dx = rstd * grad - x * (rstd * rstd * rstd * tl.sum(grad * x, axis=0) / hidden)
    tl.store(dh_ptr + row * hidden + cols, dx.to(dh_ptr.dtype.element_ty), mask=ok & (side == 0))
    tl.store(dm_ptr + row * hidden + cols, dx.to(dm_ptr.dtype.element_ty), mask=ok & (side == 1))


@triton.jit
def _mix_fwd_kernel(h_ptr, m_ptr, f_ptr, g_ptr, out_ptr, n, width, h_stride, m_stride, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    row = i // width
    h_at, m_at = row * h_stride + i - row * width, row * m_stride + i - row * width
    h = tl.load(h_ptr + h_at, mask=ok, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + m_at, mask=ok, other=0.0).to(tl.float32)
    f, g = tl.load(f_ptr + i, mask=ok, other=0.0).to(tl.float32), tl.load(g_ptr + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + i, (1 - tanh(f)) * h + tanh(g) * m, mask=ok)


@triton.jit
def _mix_bwd_kernel(
    d_ptr, h_ptr, m_ptr, f_ptr, g_ptr, dh_ptr, dm_ptr, df_ptr, dg_ptr, n, width, h_stride, m_stride,
    BLOCK: tl.constexpr,
):  # fmt: skip
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    row = i // width
    h_at, m_at = row * h_stride + i - row * width, row * m_stride + i - row * width
    d = tl.load(d_ptr + i, mask=ok, other=0.0)
    h = tl.load(h_ptr + h_at, mask=ok, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + m_at, mask=ok, other=0.0).to(tl.float32)
    tf = tanh(tl.load(f_ptr + i, mask=ok, other=0.0).to(tl.float32))
    tg = tanh(tl.load(g_ptr + i, mask=ok, other=0.0).to(tl.float32))
    tl.store(dh_ptr + i, (d * (1 - tf)).to(dh_ptr.dtype.element_ty), mask=ok)
    tl.store(dm_ptr + i, (d * tg).to(dm_ptr.dtype.element_ty), mask=ok)
    tl.store(df_ptr + i, (-d * h * (1 - tf * tf)).to(df_ptr.dtype.element_ty), mask=ok)
    tl.store(dg_ptr + i, (d * m * (1 - tg * tg)).to(dg_ptr.dtype.element_ty), mask=ok)


@triton.jit
def _attn_gate_fwd_kernel(a_ptr, gate_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    a = tl.load(a_ptr + i, mask=ok, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + i, (a * tl.sigmoid(gate)).to(out_ptr.dtype.element_ty), mask=ok)


@triton.jit
def _attn_gate_bwd_kernel(d_ptr, a_ptr, gate_ptr, da_ptr, dgate_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    d = tl.load(d_ptr + i, mask=ok, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + i, mask=ok, other=0.0).to(tl.float32)
    sig = tl.sigmoid(tl.load(gate_ptr + i, mask=ok, other=0.0).to(tl.float32))
    tl.store(da_ptr + i, (d * sig).to(da_ptr.dtype.element_ty), mask=ok)
    tl.store(dgate_ptr + i, (d * a * sig * (1.0 - sig)).to(dgate_ptr.dtype.element_ty), mask=ok)


class _Elementwise(torch.autograd.Function):
    """``kernels[0](*inputs, out)`` for one output of the first input's shape and dtype ``dtype``; backward runs
    ``kernels[1](grad, *inputs, *grads)``, each gradient at its input's dtype."""

    @staticmethod
    def forward(ctx, kernels, dtype, *inputs):
        inputs = tuple(t.contiguous() for t in inputs)
        ctx.kernels = kernels
        ctx.save_for_backward(*inputs)
        out = torch.empty(inputs[0].shape, device=inputs[0].device, dtype=dtype)
        kernels[0][(triton.cdiv(out.numel(), _ELEMENTS),)](*inputs, out, out.numel(), BLOCK=_ELEMENTS)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inputs = ctx.saved_tensors
        grads = [torch.empty_like(t) for t in inputs]
        ctx.kernels[1][(triton.cdiv(grad.numel(), _ELEMENTS),)](
            grad.contiguous(), *inputs, *grads, grad.numel(), BLOCK=_ELEMENTS
        )
        return (None, None, *grads)


class GateInput(torch.autograd.Function):
    """``cat([norm(hidden_states), norm(message)], -1).to(dtype)`` with ``norm(x) = x.float() * rsqrt(mean(x^2) + eps)``,
    ``[..., 2 * hidden]``."""

    @staticmethod
    def forward(ctx, hidden_states, message, eps, dtype):
        width = hidden_states.shape[-1]
        hidden_rows, message_rows = _as_rows(hidden_states, width), _as_rows(message, width)
        out = torch.empty(*hidden_states.shape[:-1], 2 * width, device=message.device, dtype=dtype)
        rstd = torch.empty(hidden_rows.shape[0], 2, device=message.device, dtype=torch.float32)
        _norm_fwd_kernel[(hidden_rows.shape[0], 2)](
            hidden_rows, message_rows, out, rstd, width, hidden_rows.stride(0), message_rows.stride(0), eps,
            **_row_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows, rstd)
        ctx.shapes = hidden_states.shape, message.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden_rows, message_rows, rstd = ctx.saved_tensors
        width = hidden_rows.shape[-1]
        dh = torch.empty(hidden_rows.shape, device=hidden_rows.device, dtype=hidden_rows.dtype)
        dm = torch.empty(message_rows.shape, device=message_rows.device, dtype=message_rows.dtype)
        _norm_bwd_kernel[(rstd.shape[0], 2)](
            grad.contiguous(), hidden_rows, message_rows, rstd, dh, dm, width, hidden_rows.stride(0),
            message_rows.stride(0), **_row_launch(width),
        )  # fmt: skip
        return dh.view(ctx.shapes[0]), dm.view(ctx.shapes[1]), None, None


class _GateMix(torch.autograd.Function):
    """``(1 - tanh(forget)) * hidden + tanh(gain) * message`` in fp32 over ``hidden`` and ``message`` rows of any row
    stride; ``forget`` and ``gain`` are rows of the gate width."""

    @staticmethod
    def forward(ctx, hidden_states, message, forget, gain):
        width = hidden_states.shape[-1]
        hidden_rows, message_rows = _as_rows(hidden_states, width), _as_rows(message, width)
        forget_rows, gain_rows = forget.contiguous(), gain.contiguous()
        ctx.save_for_backward(hidden_rows, message_rows, forget_rows, gain_rows)
        ctx.shapes = tuple(t.shape for t in (hidden_states, message, forget, gain))
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        _mix_fwd_kernel[(triton.cdiv(out.numel(), _ELEMENTS),)](
            hidden_rows, message_rows, forget_rows, gain_rows, out, out.numel(), width, hidden_rows.stride(0),
            message_rows.stride(0), BLOCK=_ELEMENTS,
        )  # fmt: skip
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden_rows, message_rows, forget_rows, gain_rows = ctx.saved_tensors
        grads = [torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in ctx.saved_tensors]
        _mix_bwd_kernel[(triton.cdiv(grad.numel(), _ELEMENTS),)](
            grad.contiguous(), hidden_rows, message_rows, forget_rows, gain_rows, *grads, grad.numel(),
            hidden_rows.shape[-1], hidden_rows.stride(0), message_rows.stride(0), BLOCK=_ELEMENTS,
        )  # fmt: skip
        return tuple(g.view(shape) for g, shape in zip(grads, ctx.shapes, strict=True))


def gate_mix(hidden_states, message, forget, gain) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden_states + tanh(gain) * message`` in fp32; the gradient of each input is at its
    own dtype."""
    return _GateMix.apply(hidden_states, message, forget, gain)


def attention_gate(attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(attention.float() * sigmoid(gate.float())).to(attention.dtype)``; gradients to both."""
    return _Elementwise.apply((_attn_gate_fwd_kernel, _attn_gate_bwd_kernel), attention.dtype, attention, gate)
