"""Inkling-2-Mini's gates, each one Triton kernel pair: the message gate's ``down_proj`` input (hidden state and
message, each RMS-normalized at fp32 and joined) and its mix ``(1 - tanh(forget)) * hidden + tanh(gain) * message``,
and the attention output's ``attention * sigmoid(gate)``. Inputs may be any float dtype; one row or block of elements
is one program, with no atomic. Off CUDA the same maths runs as torch ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_ELEMENTS = 4096  # elements per mix program


@triton.jit
def _pair(a_ptr, b_ptr, row, side, cols, hidden):
    """The row's hidden state (``side`` 0) or message (``side`` 1), fp32."""
    ok = cols < hidden
    x = tl.load(a_ptr + row * hidden + cols, mask=ok & (side == 0), other=0.0).to(tl.float32)
    return x + tl.load(b_ptr + row * hidden + cols, mask=ok & (side == 1), other=0.0).to(tl.float32)


@triton.jit
def _norm_fwd_kernel(hidden_ptr, message_ptr, out_ptr, rstd_ptr, hidden, eps, BLOCK: tl.constexpr):
    row, side = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    x = _pair(hidden_ptr, message_ptr, row, side, cols, hidden)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row * 2 + side, rstd)
    tl.store(
        out_ptr + row * 2 * hidden + side * hidden + cols, (x * rstd).to(out_ptr.dtype.element_ty), mask=cols < hidden
    )


@triton.jit
def _norm_bwd_kernel(grad_ptr, hidden_ptr, message_ptr, rstd_ptr, dh_ptr, dm_ptr, hidden, BLOCK: tl.constexpr):
    row, side = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    ok = cols < hidden
    x = _pair(hidden_ptr, message_ptr, row, side, cols, hidden)
    grad = tl.load(grad_ptr + row * 2 * hidden + side * hidden + cols, mask=ok, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row * 2 + side)
    dx = rstd * grad - x * (rstd * rstd * rstd * tl.sum(grad * x, axis=0) / hidden)
    tl.store(dh_ptr + row * hidden + cols, dx.to(dh_ptr.dtype.element_ty), mask=ok & (side == 0))
    tl.store(dm_ptr + row * hidden + cols, dx.to(dm_ptr.dtype.element_ty), mask=ok & (side == 1))


@triton.jit
def _tanh(x):
    e = tl.exp(-2.0 * tl.abs(x))
    t = (1 - e) / (1 + e)
    return tl.where(x < 0, -t, t)


@triton.jit
def _mix_fwd_kernel(h_ptr, m_ptr, f_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    h, m = tl.load(h_ptr + i, mask=ok, other=0.0).to(tl.float32), tl.load(m_ptr + i, mask=ok, other=0.0).to(tl.float32)
    f, g = tl.load(f_ptr + i, mask=ok, other=0.0).to(tl.float32), tl.load(g_ptr + i, mask=ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + i, (1 - _tanh(f)) * h + _tanh(g) * m, mask=ok)


@triton.jit
def _mix_bwd_kernel(d_ptr, h_ptr, m_ptr, f_ptr, g_ptr, dh_ptr, dm_ptr, df_ptr, dg_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    d = tl.load(d_ptr + i, mask=ok, other=0.0)
    h, m = tl.load(h_ptr + i, mask=ok, other=0.0).to(tl.float32), tl.load(m_ptr + i, mask=ok, other=0.0).to(tl.float32)
    tf = _tanh(tl.load(f_ptr + i, mask=ok, other=0.0).to(tl.float32))
    tg = _tanh(tl.load(g_ptr + i, mask=ok, other=0.0).to(tl.float32))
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


class _GateNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, eps, dtype):
        hidden_states, message = hidden_states.contiguous(), message.contiguous()
        width = hidden_states.shape[-1]
        rows = hidden_states.numel() // width
        out = torch.empty(*hidden_states.shape[:-1], 2 * width, device=message.device, dtype=dtype)
        rstd = torch.empty(rows, 2, device=message.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _norm_fwd_kernel[(rows, 2)](
            hidden_states, message, out, rstd, width, eps, BLOCK=block, num_warps=8 if width > 1024 else 4
        )
        ctx.save_for_backward(hidden_states, message, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden_states, message, rstd = ctx.saved_tensors
        width = hidden_states.shape[-1]
        dh, dm = torch.empty_like(hidden_states), torch.empty_like(message)
        _norm_bwd_kernel[(rstd.shape[0], 2)](
            grad.contiguous(),
            hidden_states,
            message,
            rstd,
            dh,
            dm,
            width,
            BLOCK=triton.next_power_of_2(width),
            num_warps=8 if width > 1024 else 4,
        )
        return dh, dm, None, None


def gate_input(hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(hidden_states), norm(message)], -1).to(dtype)`` with ``norm(x) = x.float() * rsqrt(mean(x^2) +
    eps)``, ``[..., 2 * hidden]``."""
    if not message.is_cuda:
        return torch.cat([_norm(hidden_states, eps), _norm(message, eps)], dim=-1).to(dtype)
    return _GateNorm.apply(hidden_states, message, eps, dtype)


def _norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.to(torch.promote_types(x.dtype, torch.float32))
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def gate_mix(hidden_states, message, forget, gain) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden_states + tanh(gain) * message`` in fp32; the gradient of each input is at its
    own dtype."""
    if not message.is_cuda:
        dtype = torch.promote_types(message.dtype, torch.float32)
        return (1 - torch.tanh(forget.to(dtype))) * hidden_states.to(dtype) + torch.tanh(gain.to(dtype)) * message.to(
            dtype
        )
    return _Elementwise.apply((_mix_fwd_kernel, _mix_bwd_kernel), torch.float32, hidden_states, message, forget, gain)


def attention_gate(attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(attention.float() * sigmoid(gate.float())).to(attention.dtype)``; gradients to both."""
    if not attention.is_cuda:
        return (attention.float() * torch.sigmoid(gate.float())).to(attention.dtype)
    return _Elementwise.apply((_attn_gate_fwd_kernel, _attn_gate_bwd_kernel), attention.dtype, attention, gate)
