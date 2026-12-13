"""Inkling-2-Mini's layer front, the attention input of a layer, as one Triton kernel pair per use
(``HALO_FUSED_LAYER_FRONT``): a message gate's mix ``(1 - tanh(forget)) * hidden + tanh(gain) * message`` (or a plain
state) through the input RMS norm, rounded to the run dtype, in one pass per direction. Eager runs the mix, the norm
and the cast as three kernels in forward and three in backward, each moving an fp32 plane through memory.

The norm reproduces torch's ``F.rms_norm`` on fp32 input bit for bit, forward and backward, which is how the
checkpoint's ``Inkling2LoopRMSNorm`` runs (Liger's ``native`` kernel, Gemma casting). torch's CUDA kernel (128 threads,
each summing 4-element vectors at a stride of 512 elements with fused multiply-adds, a butterfly over each warp's lanes
from offset 16 down to 1, then the four warps as (w0 + w2) + (w1 + w3)) is rebuilt here with the same order, so the
statistics, and with them every output and gradient, equal torch's; the layouts are written as pairwise adds over
reshaped axes so the order does not depend on how Triton places registers.

    forward  rstd = rsqrt(sum(x * x) / N + eps),  y = (x * rstd) * w
    backward s2 = sum((dy * w) * x * rstd),  dx = (rstd / N) * fma(N * w, dy, -(x * rstd) * s2)

Only a width torch's kernel is known to reduce this way (:data:`WIDTHS`) is taken; anything else runs the eager ops."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.inkling2_message_gate import _as_rows, _join, _settle, _slot_grad
from halo.kernels.softcapped_swiglu import tanh
from halo.kernels.upcast import store_or_add

# Row widths the reduction order was checked against torch's kernel on (an RTX PRO 6000, torch 2.11).
WIDTHS = (2304,)
_LANES = 128  # torch's threads per row
_VEC = 4  # elements per thread per load
_STEP = _LANES * _VEC  # elements per sweep of the row


def supports_width(width: int) -> bool:
    return width in WIDTHS


@triton.jit
def _mix(h, m, f, g):
    return (1 - tanh(f)) * h + tanh(g) * m


@triton.jit
def _tile(s, lane, vec, n):
    """Element indices ``[LANES, VEC]`` of sweep ``s``: thread ``lane`` reads elements ``4 * lane + 512 * s + (0..3)``."""
    at = lane[:, None] * 4 + s * 512 + vec[None, :]
    return at, at < n


@triton.jit
def _fma_vectors(acc, x, y):
    """``acc`` after ``fma(x_i, y_i, acc)`` for the four elements of each lane's vector, in order."""
    p, q = tl.split(tl.reshape(x, [128, 2, 2]))
    py, qy = tl.split(tl.reshape(y, [128, 2, 2]))
    x0, x2 = tl.split(p)
    x1, x3 = tl.split(q)
    y0, y2 = tl.split(py)
    y1, y3 = tl.split(qy)
    acc = tl.fma(x0, y0, acc)
    acc = tl.fma(x1, y1, acc)
    acc = tl.fma(x2, y2, acc)
    return tl.fma(x3, y3, acc)


@triton.jit
def _row_sum(acc):
    """The 128 lane sums as torch's kernel adds them: each warp's lanes by butterfly (offsets 16, 8, 4, 2, 1), then
    warp ``w`` with warp ``w + 2`` and the two results."""
    a = tl.sum(tl.reshape(acc, [4, 2, 2, 2, 2, 2]), axis=1)
    a = tl.sum(a, axis=1)
    a = tl.sum(a, axis=1)
    a = tl.sum(a, axis=1)
    a = tl.sum(a, axis=1)
    return tl.sum(tl.sum(tl.reshape(a, [2, 2]), axis=0), axis=0)


@triton.jit
def _gate_row(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, n, h_stride, m_stride, MIX: tl.constexpr):
    h = tl.load(h_ptr + row * h_stride + at, mask=ok, other=0.0).to(tl.float32)
    if MIX:
        m = tl.load(m_ptr + row * m_stride + at, mask=ok, other=0.0).to(tl.float32)
        f = tl.load(f_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
        return _mix(h, m, f, g)
    return h


@triton.jit
def _fwd_kernel(
    h_ptr, m_ptr, f_ptr, g_ptr, w_ptr, out_ptr, out1_ptr, out2_ptr, rstd_ptr, n, h_stride, m_stride, eps,
    MIX: tl.constexpr, NOUT: tl.constexpr, SWEEPS: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    lane, vec = tl.arange(0, 128), tl.arange(0, 4)
    acc = tl.zeros([128], tl.float32)
    for s in tl.static_range(SWEEPS):
        at, ok = _tile(s, lane, vec, n)
        x = _gate_row(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, n, h_stride, m_stride, MIX)
        acc = _fma_vectors(acc, x, x)
    rstd = tl.rsqrt(tl.math.div_rn(_row_sum(acc), n * 1.0) + eps)
    tl.store(rstd_ptr + row, rstd)
    for s in tl.static_range(SWEEPS):
        at, ok = _tile(s, lane, vec, n)
        x = _gate_row(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, n, h_stride, m_stride, MIX)
        w = tl.load(w_ptr + at, mask=ok, other=0.0).to(tl.float32)
        y = ((x * rstd) * w).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * n + at, y, mask=ok)
        if NOUT > 1:
            tl.store(out1_ptr + row * n + at, y, mask=ok)
        if NOUT > 2:
            tl.store(out2_ptr + row * n + at, y, mask=ok)


@triton.jit
def _grad_in(d_ptr, d1_ptr, d2_ptr, row, at, ok, n, NIN: tl.constexpr):
    """The output gradient at fp32: with several outputs of one value, their gradients summed in the order autograd's
    slot summed them (the last output's first)."""
    if NIN == 1:
        return tl.load(d_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
    d = tl.load(d2_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
    d = d + tl.load(d1_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
    return d + tl.load(d_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)


@triton.jit
def _bwd_kernel(
    d_ptr, d1_ptr, d2_ptr, h_ptr, m_ptr, f_ptr, g_ptr, w_ptr, rstd_ptr, dh_ptr, dm_ptr, df_ptr, dg_ptr, n, h_stride,
    m_stride, inv_n,
    MIX: tl.constexpr, NIN: tl.constexpr, SWEEPS: tl.constexpr, ACC_H: tl.constexpr, ACC_M: tl.constexpr,
    EXACT: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    lane, vec = tl.arange(0, 128), tl.arange(0, 4)
    rstd = tl.load(rstd_ptr + row)
    acc = tl.zeros([128], tl.float32)
    for s in tl.static_range(SWEEPS):
        at, ok = _tile(s, lane, vec, n)
        x = _gate_row(h_ptr, m_ptr, f_ptr, g_ptr, row, at, ok, n, h_stride, m_stride, MIX)
        dy = _grad_in(d_ptr, d1_ptr, d2_ptr, row, at, ok, n, NIN)
        w = tl.load(w_ptr + at, mask=ok, other=0.0).to(tl.float32)
        # sum of ((dy * w) * x) * rstd: fma(product, rstd, acc), the product rounded first
        p, q = tl.split(tl.reshape((dy * w) * x, [128, 2, 2]))
        x0, x2 = tl.split(p)
        x1, x3 = tl.split(q)
        acc = tl.fma(x0, rstd, acc)
        acc = tl.fma(x1, rstd, acc)
        acc = tl.fma(x2, rstd, acc)
        acc = tl.fma(x3, rstd, acc)
    s2 = _row_sum(acc)
    term = rstd * inv_n
    for s in tl.static_range(SWEEPS):
        at, ok = _tile(s, lane, vec, n)
        h = tl.load(h_ptr + row * h_stride + at, mask=ok, other=0.0).to(tl.float32)
        dy = _grad_in(d_ptr, d1_ptr, d2_ptr, row, at, ok, n, NIN)
        w = tl.load(w_ptr + at, mask=ok, other=0.0).to(tl.float32)
        if MIX:
            m = tl.load(m_ptr + row * m_stride + at, mask=ok, other=0.0).to(tl.float32)
            fv = tl.load(f_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
            gv = tl.load(g_ptr + row * n + at, mask=ok, other=0.0).to(tl.float32)
            x = _mix(h, m, fv, gv)
        else:
            x = h
        d = term * tl.fma(w * n, dy, -((x * rstd) * s2))
        if MIX:
            tf, tg = tanh(fv), tanh(gv)
            store_or_add(dh_ptr, row * n + at, d * (1 - tf), ok, ACC_H, EXACT)
            store_or_add(dm_ptr, row * n + at, d * tg, ok, ACC_M, EXACT)
            tl.store(df_ptr + row * n + at, (-d * h * (1 - tf * tf)).to(df_ptr.dtype.element_ty), mask=ok)
            tl.store(dg_ptr + row * n + at, (d * m * (1 - tg * tg)).to(dg_ptr.dtype.element_ty), mask=ok)
        else:
            tl.store(dh_ptr + row * n + at, d.to(dh_ptr.dtype.element_ty), mask=ok)


def _launch(width: int) -> dict:
    return {"SWEEPS": triton.cdiv(width, _STEP), "num_warps": 4}


def _weight_rows(weight: torch.Tensor) -> torch.Tensor:
    return weight.detach().contiguous()


class GateNormCast(torch.autograd.Function):
    """``(mix(hidden, message, forget, gain) normed by the weight ``w``).to(dtype)``; see the module docstring. The
    hidden state and message may be any row stride; their gradients add into the slots, as the gate mix's do."""

    @staticmethod
    def forward(ctx, hidden_states, message, forget, gain, weight, eps, dtype, hidden_slot=None, message_slot=None):
        ctx.slots = _join(ctx, (hidden_slot, message_slot), (0, 1))
        width = hidden_states.shape[-1]
        hidden_rows, message_rows = _as_rows(hidden_states, width), _as_rows(message, width)
        forget_rows, gain_rows = forget.contiguous(), gain.contiguous()
        w = _weight_rows(weight)
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=dtype)
        rstd = torch.empty(hidden_rows.shape[0], device=hidden_states.device, dtype=torch.float32)
        _fwd_kernel[(hidden_rows.shape[0],)](
            hidden_rows, message_rows, forget_rows, gain_rows, w, out, out, out, rstd, width, hidden_rows.stride(0),
            message_rows.stride(0), eps, MIX=True, NOUT=1, **_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows, forget_rows, gain_rows, w, rstd)
        ctx.shapes = tuple(t.shape for t in (hidden_states, message, forget, gain))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden_rows, message_rows, forget_rows, gain_rows, w, rstd = ctx.saved_tensors
        width = hidden_rows.shape[-1]
        (dh, acc_h), (dm, acc_m) = (
            _slot_grad(s, t) for s, t in zip(ctx.slots, (hidden_rows, message_rows), strict=False)
        )
        grads = [dh, dm] + [torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in (forget_rows, gain_rows)]
        grad = grad.contiguous()
        _bwd_kernel[(hidden_rows.shape[0],)](
            grad, grad, grad, hidden_rows, message_rows, forget_rows, gain_rows, w, rstd, *grads, width,
            hidden_rows.stride(0), message_rows.stride(0), _inverse(width), MIX=True, NIN=1, ACC_H=acc_h,
            ACC_M=acc_m, EXACT=dh.is_cuda, **_launch(width),
        )  # fmt: skip
        slots = (*ctx.slots, None, None)
        out = (_settle(s, g, shape) for s, g, shape in zip(slots, grads, ctx.shapes, strict=True))
        return (*out, None, None, None, None, None)


class NormCast(torch.autograd.Function):
    """``n`` bf16 copies (``dtype``) of the weighted RMS norm of an fp32 ``x``; their gradients sum into the norm's
    input gradient in autograd's order for ``n`` casts of one tensor (the last copy's first)."""

    @staticmethod
    def forward(ctx, x, weight, eps, dtype, copies):
        width = x.shape[-1]
        rows = _as_rows(x, width)
        w = _weight_rows(weight)
        outs = [torch.empty(x.shape, device=x.device, dtype=dtype) for _ in range(copies)]
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        _fwd_kernel[(rows.shape[0],)](
            rows, rows, rows, rows, w, *(outs + outs[:1] * (3 - copies)), rstd, width, rows.stride(0), 0, eps,
            MIX=False, NOUT=copies, **_launch(width),
        )  # fmt: skip
        ctx.save_for_backward(rows, w, rstd)
        ctx.shape, ctx.copies = x.shape, copies
        return tuple(outs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        rows, w, rstd = ctx.saved_tensors
        width = rows.shape[-1]
        grads = [torch.zeros(ctx.shape, device=rows.device, dtype=torch.bfloat16) if g is None else g for g in grads]
        grads = [g.contiguous() for g in grads]
        grads = grads + grads[:1] * (3 - ctx.copies)
        dx = torch.empty(rows.shape, device=rows.device, dtype=torch.float32)
        _bwd_kernel[(rows.shape[0],)](
            *grads, rows, rows, rows, rows, w, rstd, dx, dx, dx, dx, width, rows.stride(0), 0, _inverse(width),
            MIX=False, NIN=ctx.copies, ACC_H=False, ACC_M=False, EXACT=dx.is_cuda, **_launch(width),
        )  # fmt: skip
        return dx.view(ctx.shape), None, None, None, None


def _inverse(width: int) -> float:
    """``1 / width`` rounded to fp32 as torch's kernel forms it."""
    return float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(width), dtype=torch.float32))


def gate_norm_cast(hidden_states, message, forget, gain, weight, eps, dtype, hidden_slot=None, message_slot=None):
    return GateNormCast.apply(hidden_states, message, forget, gain, weight, eps, dtype, hidden_slot, message_slot)


def norm_cast(x, weight, eps, dtype, copies: int = 1) -> tuple[torch.Tensor, ...]:
    return NormCast.apply(x, weight, eps, dtype, copies)
