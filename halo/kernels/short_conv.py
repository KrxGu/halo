"""Inkling 2's short causal convolution with its residual, ``(x[t] + sum_l w[t, l] * x[t - l]) / scale``, as one Triton
kernel per direction in place of eager's casts, copies, add and scale. Taps are ``taps[l]`` ``[K, C]`` plus, for the
dynamic convolution, ``dyn[t, head, l]``; taps reaching before the row or the packed document are zero. The taps'
gradient is a partial per token stripe summed in torch (no atomic)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_flag import uses_fewer_kernels

_BT, _ITERS, _BC = 32, 2, 128


@triton.jit
def _taps(taps_ptr, dyn_ptr, t, valid, c, lag, width, dyn_stride, head, HAS_DYN: tl.constexpr):
    w = tl.load(taps_ptr + lag * width + c, mask=c < width, other=0.0)[None, :]
    if HAS_DYN:
        w = w + tl.load(dyn_ptr + t.to(tl.int64) * dyn_stride + head, mask=valid, other=0.0).to(tl.float32)[:, None]
    return w


@triton.jit
def _as_like(v, like_ptr):
    """The fp32 ``v`` rounded to ``like_ptr``'s dtype and back to fp32. bf16 rounds to nearest even on the bits, as a GPU's
    cast and torch's do (Triton's interpreter truncates), so a wider gradient meets the narrower one's value exactly."""
    if like_ptr.dtype.element_ty == tl.bfloat16:
        bits = v.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        rounded = tl.where(v != v, 0x7FC0, rounded)
        return (rounded.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    return v.to(like_ptr.dtype.element_ty).to(tl.float32)


@triton.jit
def _fwd_kernel(
    x_ptr, taps_ptr, dyn_ptr, pos_ptr, out_ptr, res_ptr, tokens, length, width, dyn_stride, scale,
    K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, HAS_DYN: tl.constexpr, HAS_POS: tl.constexpr,
    HAS_RES: tl.constexpr,
):  # fmt: skip
    # The conv output is rounded to x's dtype, as the module returns it; with HAS_RES the residual is then added in fp32
    # and the sum rounded to out's dtype (what ``(res.float() + conv.float()).to(out)`` gives), without the conv
    # output written. Without it, out has x's dtype and the rounding is the store's.
    cb, tb = tl.program_id(0), tl.program_id(1)
    t = tb * BT + tl.arange(0, BT)
    c = cb * BC + tl.arange(0, BC)
    cmask = (c < width)[None, :]
    live = t < tokens
    off = t[:, None].to(tl.int64) * width + c[None, :]
    acc = tl.load(x_ptr + off, mask=live[:, None] & cmask, other=0.0).to(tl.float32)
    for lag in tl.static_range(K):
        ok = live & (t % length >= lag)
        if HAS_POS:
            ok = ok & (tl.load(pos_ptr + t, mask=live, other=0) >= lag)
        xl = tl.load(x_ptr + off - lag * width, mask=ok[:, None] & cmask, other=0.0).to(tl.float32)
        w = _taps(taps_ptr, dyn_ptr, t, live, c, lag, width, dyn_stride, cb * K + lag, HAS_DYN)
        acc += w * xl
    y = (acc / scale).to(x_ptr.dtype.element_ty).to(tl.float32)
    if HAS_RES:
        y = tl.load(res_ptr + off, mask=live[:, None] & cmask, other=0.0).to(tl.float32) + y
        if out_ptr.dtype.element_ty == tl.bfloat16:  # round to nearest even on the bits, as residual_sum's kernel does
            bits = y.to(tl.uint32, bitcast=True)
            rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
            rounded = tl.where(y != y, 0x7FC0, rounded)
            tl.store(
                out_ptr + off, rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=live[:, None] & cmask
            )
        else:
            tl.store(out_ptr + off, y.to(out_ptr.dtype.element_ty), mask=live[:, None] & cmask)
    else:
        tl.store(out_ptr + off, y.to(out_ptr.dtype.element_ty), mask=live[:, None] & cmask)


@triton.jit
def _bwd_kernel(
    g_ptr, x_ptr, taps_ptr, dyn_ptr, pos_ptr, dx_ptr, dtaps_ptr, ddyn_ptr, dg_ptr, tokens, length, width, dyn_stride,
    scale, K: tl.constexpr, KP: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, ITERS: tl.constexpr,
    HAS_DYN: tl.constexpr, HAS_POS: tl.constexpr, WRITE_G: tl.constexpr,
):  # fmt: skip
    # The gradient is read rounded to x's dtype (the conv output's own dtype, so a no-op for the plain convolution; a
    # wider gradient of a fused sum is rounded as autograd's cast to the output's dtype would). WRITE_G also stores that
    # rounded gradient at dg's dtype: the residual operand's gradient of a fused sum.
    # Source token t feeds output t + lag through w[t + lag, lag], so dx sums the later gradients; the taps' gradient
    # at lag is g[t] * x[t - lag], summed over the stripe's tokens (and over the head's channels for ``dyn``).
    cb, stripe = tl.program_id(0), tl.program_id(1)
    c = cb * BC + tl.arange(0, BC)
    cmask = (c < width)[None, :]
    for i in tl.static_range(ITERS):
        t = (stripe * ITERS + i) * BT + tl.arange(0, BT)
        live = t < tokens
        off = t[:, None].to(tl.int64) * width + c[None, :]
        g_raw = _as_like(tl.load(g_ptr + off, mask=live[:, None] & cmask, other=0.0).to(tl.float32), x_ptr)
        if WRITE_G:
            tl.store(dg_ptr + off, g_raw.to(dg_ptr.dtype.element_ty), mask=live[:, None] & cmask)
        g = g_raw / scale
        dx = g
        for lag in tl.static_range(K):
            ahead = live & (t % length + lag < length)
            if HAS_POS:
                ahead = ahead & (tl.load(pos_ptr + t + lag, mask=ahead, other=0) >= lag)
            gl = (
                _as_like(
                    tl.load(g_ptr + off + lag * width, mask=ahead[:, None] & cmask, other=0.0).to(tl.float32), x_ptr
                )
                / scale
            )
            w = _taps(taps_ptr, dyn_ptr, t + lag, ahead, c, lag, width, dyn_stride, cb * K + lag, HAS_DYN)
            dx += tl.where(ahead[:, None], w, 0.0) * gl
            if HAS_DYN:
                back = live & (t % length >= lag)
                if HAS_POS:
                    back = back & (tl.load(pos_ptr + t, mask=live, other=0) >= lag)
                prod = g * tl.load(x_ptr + off - lag * width, mask=back[:, None] & cmask, other=0.0).to(tl.float32)
                tl.store(
                    ddyn_ptr + t.to(tl.int64) * dyn_stride + cb * K + lag,
                    tl.sum(prod, axis=1).to(ddyn_ptr.dtype.element_ty),
                    mask=live,
                )
        tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=live[:, None] & cmask)
    for lag in tl.static_range(K):
        prod = tl.zeros([BT, BC], tl.float32)
        for i in tl.static_range(ITERS):
            t = (stripe * ITERS + i) * BT + tl.arange(0, BT)
            live = t < tokens
            back = live & (t % length >= lag)
            if HAS_POS:
                back = back & (tl.load(pos_ptr + t, mask=live, other=0) >= lag)
            off = t[:, None].to(tl.int64) * width + c[None, :]
            g = _as_like(tl.load(g_ptr + off, mask=back[:, None] & cmask, other=0.0).to(tl.float32), x_ptr)
            prod += g * tl.load(x_ptr + off - lag * width, mask=back[:, None] & cmask, other=0.0).to(tl.float32)
        tl.store(dtaps_ptr + (stripe * KP + lag) * width + c, tl.sum(prod, axis=0) / scale, mask=c < width)


def _launch_args(x, taps, dyn, positions):
    batch, length, width = x.shape
    heads = 1 if dyn is None else dyn.shape[-1] // taps.shape[0]
    block = _BC if dyn is None else width // heads
    return batch * length, length, width, heads, block, dyn is not None, positions is not None


class _ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, taps, dyn, positions, scale):
        x, taps = x.contiguous(), taps.contiguous()
        dyn = None if dyn is None else dyn.contiguous()
        ctx.save_for_backward(x, taps, dyn, positions)
        ctx.scale = scale
        tokens, length, width, heads, block, has_dyn, has_pos = _launch_args(x, taps, dyn, positions)
        out = torch.empty_like(x)
        _fwd_kernel[(triton.cdiv(width, block), triton.cdiv(tokens, _BT))](
            x, taps, dyn, positions, out, x, tokens, length, width, heads * taps.shape[0], scale,
            K=taps.shape[0], BT=_BT, BC=block, HAS_DYN=has_dyn, HAS_POS=has_pos, HAS_RES=False,
        )  # fmt: skip
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, taps, dyn, positions = ctx.saved_tensors
        grad = grad.contiguous()
        tokens, length, width, heads, block, has_dyn, has_pos = _launch_args(x, taps, dyn, positions)
        k, stripes = taps.shape[0], triton.cdiv(tokens, _BT * _ITERS)
        dx = torch.empty_like(x)
        dtaps = torch.empty(stripes, triton.next_power_of_2(k), width, device=x.device, dtype=torch.float32)
        ddyn = None if dyn is None else torch.empty_like(dyn)
        _bwd_kernel[(triton.cdiv(width, block), stripes)](
            grad, x, taps, dyn, positions, dx, dtaps, ddyn, dx, tokens, length, width, heads * k, ctx.scale,
            K=k, KP=triton.next_power_of_2(k), BT=_BT, BC=block, ITERS=_ITERS, HAS_DYN=has_dyn, HAS_POS=has_pos,
            WRITE_G=False,
        )  # fmt: skip
        if uses_fewer_kernels() and not ctx.needs_input_grad[1]:
            return dx, None, ddyn, None, None
        return dx, dtaps[:, :k].sum(0), ddyn, None, None


def short_conv(x, taps, scale: float, dyn=None, positions=None):
    """``x`` ``[batch, length, C]``, ``taps`` ``[K, C]`` (lag 0 first), optional ``dyn`` ``[batch, length, heads * K]``
    and one row's ``positions`` ``[length]``: ``(x + sum_l (taps[l] + dyn[..., l]) * x shifted by l) / scale`` in fp32,
    rounded to ``x.dtype``. Gradients to ``x``, ``taps`` and ``dyn``."""
    return _ShortConv.apply(x, taps.float(), dyn, positions, scale)
