"""Inkling-2-Mini's layer tail, fused (``HALO_FUSED_LAYER_TAIL``). The short convolution and the residual sum after it
are one pass: the convolution output is rounded to its input's dtype in registers, as the module returns it, then added
to the residual operand in fp32 and rounded to the result's dtype, so the convolution output is never written or read
back. Backward is the convolution's own kernel, which also writes the sum's gradient for the residual operand (the
gradient rounded to the convolution's dtype, then to the operand's), in the same pass over the gradient. Outputs and
gradients equal ``short_conv`` followed by ``residual_sum`` bit for bit."""

from __future__ import annotations

import torch
import triton
from torch.autograd.function import once_differentiable

from halo.kernels.fused_flag import uses_fewer_kernels
from halo.kernels.short_conv import _BT, _ITERS, _bwd_kernel, _fwd_kernel, _launch_args


class _ConvSum(torch.autograd.Function):
    """``(residual.float() + conv(x).float()).to(dtype)`` for a static short convolution, ``conv(x)`` rounded to
    ``x.dtype``; ``residual`` None is ``conv(x).to(dtype)``. Gradients to ``x``, ``taps`` and ``residual``."""

    @staticmethod
    def forward(ctx, x, taps, residual, positions, scale, dtype):
        x, taps = x.contiguous(), taps.contiguous()
        if residual is not None:
            residual = residual.contiguous()
        ctx.save_for_backward(x, taps, positions)
        ctx.scale, ctx.res_dtype = scale, None if residual is None else residual.dtype
        tokens, length, width, heads, block, has_dyn, has_pos = _launch_args(x, taps, None, positions)
        out = torch.empty(x.shape, device=x.device, dtype=dtype)
        _fwd_kernel[(triton.cdiv(width, block), triton.cdiv(tokens, _BT))](
            x, taps, taps, positions, out, x if residual is None else residual, tokens, length, width, taps.shape[0],
            scale, K=taps.shape[0], BT=_BT, BC=block, HAS_DYN=False, HAS_POS=has_pos, HAS_RES=residual is not None,
        )  # fmt: skip
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, taps, positions = ctx.saved_tensors
        grad = grad.contiguous()
        tokens, length, width, heads, block, has_dyn, has_pos = _launch_args(x, taps, None, positions)
        k, stripes = taps.shape[0], triton.cdiv(tokens, _BT * _ITERS)
        write_g = ctx.res_dtype is not None and ctx.needs_input_grad[2]
        dx = torch.empty_like(x)
        dg = torch.empty(x.shape, device=x.device, dtype=ctx.res_dtype) if write_g else dx
        dtaps = torch.empty(stripes, triton.next_power_of_2(k), width, device=x.device, dtype=torch.float32)
        _bwd_kernel[(triton.cdiv(width, block), stripes)](
            grad, x, taps, taps, positions, dx, dtaps, taps, dg, tokens, length, width, k, ctx.scale,
            K=k, KP=triton.next_power_of_2(k), BT=_BT, BC=block, ITERS=_ITERS, HAS_DYN=False, HAS_POS=has_pos,
            WRITE_G=write_g,
        )  # fmt: skip
        if uses_fewer_kernels() and not ctx.needs_input_grad[1]:
            dtaps = None
        else:
            dtaps = dtaps[:, :k].sum(0)
        return dx, dtaps, dg if write_g else None, None, None, None


def conv_residual_sum(x, taps, scale: float, residual, dtype, positions=None) -> torch.Tensor:
    """``x`` ``[batch, length, C]``, ``taps`` ``[K, C]`` (lag 0 first), one row's ``positions`` ``[length]``:
    ``(residual.float() + short_conv(x, taps, scale).float()).to(dtype)``; no ``residual``, ``short_conv(...).to(dtype)``."""
    return _ConvSum.apply(x, taps.float(), residual, positions, scale, dtype)
