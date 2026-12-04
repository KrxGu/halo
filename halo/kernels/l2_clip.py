"""Inkling 2's L2 clip, ``x * min(1, threshold / (|x * scale| + 1e-6))`` per head vector, with the optional learned scale
and per-token log scale, as one Triton kernel per direction in place of eager's cast, scale, norm, clamp, multiply and
cast passes (and their backward). A program owns a block of tokens of one head, so the scale's gradient is a partial per
block summed in torch: repeatable, no atomic. Off CUDA, or for a head width that is not a power of two, the same
formulas run as torch ops, which is what the CPU tests check against."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_EPS = 1e-6


def _uses_kernel(x: torch.Tensor) -> bool:
    return x.is_cuda and x.shape[-1] == triton.next_power_of_2(x.shape[-1])


def _flat(tau):
    return None if tau is None else tau.reshape(-1)


def _rows(width: int) -> int:
    return max(16, 4096 // width)


@triton.jit
def _fwd_kernel(
    x_ptr, scale_ptr, tau_ptr, out_ptr, tokens, heads, threshold,
    D: tl.constexpr, ROWS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr,
):  # fmt: skip
    head, block = tl.program_id(0), tl.program_id(1)
    token = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    live = (token < tokens)[:, None]
    offsets = token[:, None].to(tl.int64) * (heads * D) + head * D + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    if HAS_SCALE:
        x = x * tl.load(scale_ptr + head * D + cols)[None, :]
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    y = (x * tl.minimum(threshold / (norm + 1e-6), 1.0)[:, None]).to(out_ptr.dtype.element_ty)
    if HAS_TAU:
        tau = tl.load(tau_ptr + token, mask=token < tokens, other=0.0)
        y = (y.to(tl.float32) * tau[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, y, mask=live)


@triton.jit
def _bwd_kernel(
    grad_ptr, x_ptr, scale_ptr, tau_ptr, dx_ptr, dscale_ptr, tokens, heads, threshold,
    D: tl.constexpr, ROWS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr,
):  # fmt: skip
    # With s = x * scale, n = |s|, c = min(1, T / (n + e)) and y = c * s: where clipped, ds = c * g - s * c * (g . s) / ((n + e) * n).
    head, block = tl.program_id(0), tl.program_id(1)
    token = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    live = (token < tokens)[:, None]
    offsets = token[:, None].to(tl.int64) * (heads * D) + head * D + cols[None, :]
    g = tl.load(grad_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=live, other=0.0).to(tl.float32)
    if HAS_TAU:
        g = g * tl.load(tau_ptr + token, mask=token < tokens, other=0.0)[:, None]
    s = x
    if HAS_SCALE:
        scale = tl.load(scale_ptr + head * D + cols)[None, :]
        s = x * scale
    norm = tl.sqrt(tl.sum(s * s, axis=1))
    c = threshold / (norm + 1e-6)
    shrink = c * tl.sum(g * s, axis=1) / ((norm + 1e-6) * tl.maximum(norm, 1e-30))
    ds = tl.where((c < 1.0)[:, None], c[:, None] * g - s * shrink[:, None], g)
    if HAS_SCALE:
        tl.store(dscale_ptr + (block * heads + head) * D + cols, tl.sum(ds * x, axis=0))
        ds = ds * scale
    tl.store(dx_ptr + offsets, ds.to(dx_ptr.dtype.element_ty), mask=live)


def _compute_dtype(x):
    return torch.promote_types(x.dtype, torch.float32)


def _torch_forward(x, threshold, scale, tau):
    f = _compute_dtype(x)
    xs = x.to(f) if scale is None else x.to(f) * scale.to(f)
    clip = (threshold / (torch.linalg.vector_norm(xs, dim=-1, keepdim=True) + _EPS)).clamp(max=1.0)
    out = (xs * clip).to(x.dtype)
    return out if tau is None else (out.to(f) * tau[..., None, None]).to(x.dtype)


def _torch_backward(grad, x, threshold, scale, tau):
    f = _compute_dtype(x)
    g, x = grad.to(f), x.to(f)
    g = g if tau is None else g * tau[..., None, None]
    s = x if scale is None else x * scale.to(f)
    norm = torch.linalg.vector_norm(s, dim=-1, keepdim=True)
    c = threshold / (norm + _EPS)
    shrunk = c * g - s * (c * (g * s).sum(-1, keepdim=True) / ((norm + _EPS) * norm.clamp_min(1e-30)))
    ds = torch.where(c < 1.0, shrunk, g)
    return ds * (1.0 if scale is None else scale.to(f)), None if scale is None else ds * x


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, scale, tau):
        ctx.save_for_backward(x, scale, tau)
        ctx.threshold = threshold
        if not _uses_kernel(x):
            return _torch_forward(x, threshold, scale, tau)
        x = x.contiguous()
        out = torch.empty_like(x)
        heads, width = x.shape[-2:]
        tokens = x.numel() // (heads * width)
        _fwd_kernel[(heads, triton.cdiv(tokens, _rows(width)))](
            x, scale, _flat(tau), out, tokens, heads, threshold, D=width, ROWS=_rows(width),
            HAS_SCALE=scale is not None, HAS_TAU=tau is not None,
        )  # fmt: skip
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, scale, tau = ctx.saved_tensors
        if not _uses_kernel(x):
            dx, dscale = _torch_backward(grad, x, ctx.threshold, scale, tau)
            if scale is not None:
                dscale = dscale.sum(tuple(range(x.dim() - 2))).to(scale.dtype)
            return dx.to(x.dtype), None, dscale, None
        grad, x = grad.contiguous(), x.contiguous()
        heads, width = x.shape[-2:]
        tokens, rows = x.numel() // (heads * width), _rows(width)
        blocks = triton.cdiv(tokens, rows)
        dx = torch.empty_like(x)
        partial = None if scale is None else torch.empty(blocks, heads, width, device=x.device, dtype=torch.float32)
        _bwd_kernel[(heads, blocks)](
            grad, x, scale, _flat(tau), dx, partial, tokens, heads, ctx.threshold, D=width, ROWS=rows,
            HAS_SCALE=scale is not None, HAS_TAU=tau is not None,
        )  # fmt: skip
        return dx, None, None if scale is None else partial.sum(0).to(scale.dtype), None


def l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None, tau: torch.Tensor | None = None):
    """``x`` ``[..., heads, width]`` with its ``scale`` ``[heads, width]`` applied, every head vector shrunk to norm
    ``threshold`` if longer, rounded to ``x.dtype``, then times ``tau`` ``[...]`` (per token) and rounded again, as
    ``Inkling2LoopL2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` compute it. Gradients to ``x`` and ``scale``."""
    return _L2Clip.apply(x, threshold, scale, None if tau is None else tau.expand(x.shape[:-2]))
