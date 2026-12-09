"""Inkling-2-Mini's layer tail from the MLP message gate on, ``HALO_FUSED_LAYER_TAIL_NORM``: the gate's mix
``(1 - tanh(forget)) * hidden + tanh(gain) * message`` (fp32), the weighted RMS norm after it (torch's
``F.rms_norm``, fp32 with an fp32 weight) and the cast to the run dtype, in one Triton kernel per direction. The mix
output, the norm's fp32 output and their reads never reach memory; the backward recomputes the mix output from the four
inputs the mix backward already saves.

Bit-equal to the chain it replaces, so the kernels reproduce aten's two row kernels (``vectorized_layer_norm_kernel`` and
``layer_norm_grad_input_kernel_vectorized``, ``rms_norm`` mode, 256 threads, vector of 4) operation for operation: a
thread's partial sum runs over its vectors ``t, t + 256, ...`` and their four elements in order with a fused
multiply-add; the 32 lanes of a warp then combine as a shuffle-down tree (``l + (l + 16)``, then 8, 4, 2, 1), the warps
as the same tree over the eight of them. Each tree level is a sum over an axis of size two, which is exactly one add.
The norm weight must not need a gradient (it is frozen under LoRA); the caller falls back to the unfused chain then."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.grad_slot import GradSlot
from halo.kernels.inkling2_message_gate import _join, _settle, _slot_grad
from halo.kernels.softcapped_swiglu import tanh
from halo.kernels.upcast import store_or_add

THREADS = 256  # aten's norm kernels' block: 8 warps of 32 lanes
VEC = 4  # elements per thread per vector


def supports(width: int) -> bool:
    """Widths aten's vectorized kernels take and this kernel's one-row block holds."""
    return width % VEC == 0 and 0 < width <= 1 << 14


@triton.jit
def _block_sum(s):
    """The sum of aten's 256 per-thread partials ``s``: each warp's shuffle-down tree, then the warps' tree."""
    v = tl.sum(tl.reshape(s, (8, 2, 16)), axis=1)
    v = tl.sum(tl.reshape(v, (8, 2, 8)), axis=1)
    v = tl.sum(tl.reshape(v, (8, 2, 4)), axis=1)
    v = tl.sum(tl.reshape(v, (8, 2, 2)), axis=1)
    v = tl.sum(v, axis=1)
    v = tl.sum(tl.reshape(v, (2, 4)), axis=0)
    v = tl.sum(tl.reshape(v, (2, 2)), axis=0)
    return tl.sum(v, axis=0)


@triton.jit
def _columns(x):
    """The four columns of a ``[256, 4]`` tile."""
    pair = tl.reshape(x, (256, 2, 2))
    even, odd = tl.split(pair)  # elements 0, 2 and 1, 3
    c0, c2 = tl.split(even)
    c1, c3 = tl.split(odd)
    return c0, c1, c2, c3


@triton.jit
def _tile(it, threads, lanes, width):
    """The element offsets in a row of vector ``it * 256 + thread``'s four elements, and which are in the row."""
    at = (it * 256 + threads)[:, None] * 4 + lanes[None, :]
    return at, at < width


@triton.jit
def _mixed(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, width, h_stride, m_stride):
    """``(1 - tanh(forget)) * hidden + tanh(gain) * message``, fp32, at row ``row``'s elements ``at``, and the two
    tanh terms; as ``_mix_fwd_kernel``."""
    h = tl.load(h_ptr + row * h_stride + at, mask=ok, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * m_stride + at, mask=ok, other=0.0).to(tl.float32)
    tf = tanh(tl.load(f_ptr + row * width + at, mask=ok, other=0.0).to(tl.float32))
    tg = tanh(tl.load(g_ptr + row * width + at, mask=ok, other=0.0).to(tl.float32))
    return (1 - tf) * h + tg * m, h, m, tf, tg


@triton.jit
def _fwd_kernel(
    h_ptr, m_ptr, f_ptr, g_ptr, w_ptr, out_ptr, rstd_ptr, width, h_stride, m_stride, eps,
    ITERS: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    threads, lanes = tl.arange(0, 256), tl.arange(0, 4)
    s = tl.zeros((256,), dtype=tl.float32)
    for it in tl.static_range(ITERS):
        at, ok = _tile(it, threads, lanes, width)
        x = _mixed(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, width, h_stride, m_stride)[0]
        c0, c1, c2, c3 = _columns(x)
        s = tl.fma(c0, c0, s)
        s = tl.fma(c1, c1, s)
        s = tl.fma(c2, c2, s)
        s = tl.fma(c3, c3, s)
    mean_square = tl.math.div_rn(_block_sum(s), width.to(tl.float32))
    rstd = tl.rsqrt(mean_square + eps)
    tl.store(rstd_ptr + row, rstd)
    for it in tl.static_range(ITERS):
        at, ok = _tile(it, threads, lanes, width)
        x = _mixed(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, width, h_stride, m_stride)[0]
        w = tl.load(w_ptr + at, mask=ok, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * width + at, (w * (rstd * x)).to(out_ptr.dtype.element_ty), mask=ok)


@triton.jit
def _bwd_kernel(
    d_ptr, h_ptr, m_ptr, f_ptr, g_ptr, w_ptr, rstd_ptr, dh_ptr, dm_ptr, df_ptr, dg_ptr, width, h_stride, m_stride,
    term, ITERS: tl.constexpr, ACC_H: tl.constexpr, ACC_M: tl.constexpr, EXACT: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    threads, lanes = tl.arange(0, 256), tl.arange(0, 4)
    rstd = tl.load(rstd_ptr + row)
    s = tl.zeros((256,), dtype=tl.float32)
    for it in tl.static_range(ITERS):
        at, ok = _tile(it, threads, lanes, width)
        x = _mixed(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, width, h_stride, m_stride)[0]
        w = tl.load(w_ptr + at, mask=ok, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + row * width + at, mask=ok, other=0.0).to(tl.float32)
        a0, a1, a2, a3 = _columns((dy * w) * x)
        s = tl.fma(a0, rstd, s)
        s = tl.fma(a1, rstd, s)
        s = tl.fma(a2, rstd, s)
        s = tl.fma(a3, rstd, s)
    total = _block_sum(s)
    for it in tl.static_range(ITERS):
        at, ok = _tile(it, threads, lanes, width)
        x, h, m, tf, tg = _mixed(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, width, h_stride, m_stride)
        w = tl.load(w_ptr + at, mask=ok, other=0.0).to(tl.float32)
        dy = tl.load(d_ptr + row * width + at, mask=ok, other=0.0).to(tl.float32)
        # The norm's input gradient, which is the mix output's.
        d = tl.fma(-(x * rstd), total, width.to(tl.float32) * w * dy) * (term * rstd)
        store_or_add(dh_ptr, row * width + at, d * (1 - tf), ok, ACC_H, EXACT)
        store_or_add(dm_ptr, row * width + at, d * tg, ok, ACC_M, EXACT)
        tl.store(df_ptr + row * width + at, (-d * h * (1 - tf * tf)).to(df_ptr.dtype.element_ty), mask=ok)
        tl.store(dg_ptr + row * width + at, (d * m * (1 - tg * tg)).to(dg_ptr.dtype.element_ty), mask=ok)


def _launch(width: int) -> dict:
    return {"ITERS": triton.cdiv(width // VEC, THREADS), "num_warps": 4}


class _GateMixNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, forget, gain, weight, eps, dtype, hidden_slot=None, message_slot=None):
        from halo.kernels.inkling2_message_gate import _as_rows  # noqa: PLC0415

        ctx.slots = _join(ctx, (hidden_slot, message_slot), (0, 1))
        width = hidden_states.shape[-1]
        hidden_rows, message_rows = _as_rows(hidden_states, width), _as_rows(message, width)
        forget_rows, gain_rows, weight = forget.contiguous(), gain.contiguous(), weight.contiguous()
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=dtype)
        rstd = torch.empty(hidden_rows.shape[0], device=hidden_states.device, dtype=torch.float32)
        _fwd_kernel[(hidden_rows.shape[0],)](
            hidden_rows, message_rows, forget_rows, gain_rows, weight, out, rstd, width, hidden_rows.stride(0),
            message_rows.stride(0), eps, **_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows, forget_rows, gain_rows, weight, rstd)
        ctx.shapes = tuple(t.shape for t in (hidden_states, message, forget, gain))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden_rows, message_rows, forget_rows, gain_rows, weight, rstd = ctx.saved_tensors
        (dh, acc_h), (dm, acc_m) = (_slot_grad(s, t) for s, t in zip(ctx.slots, (hidden_rows, message_rows)))
        grads = [dh, dm] + [torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in (forget_rows, gain_rows)]
        width = hidden_rows.shape[-1]
        term = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(width), dtype=torch.float32))
        _bwd_kernel[(hidden_rows.shape[0],)](
            grad.contiguous(), hidden_rows, message_rows, forget_rows, gain_rows, weight, rstd, *grads, width,
            hidden_rows.stride(0), message_rows.stride(0), term, ACC_H=acc_h, ACC_M=acc_m, EXACT=dh.is_cuda,
            **_launch(width),
        )  # fmt: skip
        slots = (*ctx.slots, None, None)
        needs = ctx.needs_input_grad
        out = []
        for index, (s, g, shape) in enumerate(zip(slots, grads, ctx.shapes, strict=True)):
            out.append(_settle(s, g, shape) if needs[index] or s is not None else None)
        return (*out, None, None, None, None, None)


def gate_mix_norm(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget: torch.Tensor,
    gain: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
    hidden_slot: GradSlot | None = None,
    message_slot: GradSlot | None = None,
) -> torch.Tensor:
    """``F.rms_norm(gate_mix(hidden_states, message, forget, gain), (width,), weight, eps).to(dtype)``, ``weight``
    frozen; the gradient of each input is at its own dtype, the hidden state's and the message's summed into their
    slots where given."""
    return _GateMixNorm.apply(hidden_states, message, forget, gain, weight, eps, dtype, hidden_slot, message_slot)
