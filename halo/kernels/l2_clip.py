"""Inkling 2's L2 clip, ``x * min(1, threshold / (|x * scale| + 1e-6))`` per head vector, with the optional learned scale
and per-token log scale, as one Triton kernel per direction in place of eager's cast, scale, norm, clamp, multiply and
cast passes (and their backward). A program owns a block of tokens of one head, so the scale's gradient is a partial per
block summed in torch: repeatable, no atomic. The head width must be a power of two; the caller runs the upstream clip
for any other."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.fused_flag import uses_fewer_kernels, uses_lean_copies


def _flat(tau):
    return None if tau is None else tau.reshape(-1)


def _rows(width: int) -> int:
    return max(16, 4096 // width)


def _addressed(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """``(t, (length, batch, token, head strides))``: where ``[batch, token, head]`` sits in ``t``. Under the lean-copies
    switch a 4-D ``[B, L, H, D]`` with unit last stride is read in place (a transposed ``[B, H, L, D]`` needs no copy);
    anything else is made contiguous. A 4-D tensor always reports its own strides, so every operand of one launch
    shares ``length``; other ranks are one batch of every token."""
    if not (uses_lean_copies() and t.dim() == 4 and t.stride(-1) == 1):
        t = t.contiguous()
    if t.dim() == 4:
        return t, (t.shape[1], *t.stride()[:3])
    heads, width = t.shape[-2:]
    return t, (max(t.numel() // (heads * width), 1), 0, heads * width, width)


@triton.jit
def _at(token, head, cols, length, s_batch, s_token, s_head):
    batch = token // length
    return (
        batch[:, None].to(tl.int64) * s_batch
        + (token - batch * length)[:, None].to(tl.int64) * s_token
        + head.to(tl.int64) * s_head
        + cols[None, :]
    )


@triton.jit
def _fwd_kernel(
    x_ptr, scale_ptr, tau_ptr, out_ptr, tokens, heads, threshold, length, x_b, x_t, x_h, out_b, out_t, out_h,
    D: tl.constexpr, ROWS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr,
):  # fmt: skip
    head, block = tl.program_id(0), tl.program_id(1)
    token = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    live = (token < tokens)[:, None]
    x = tl.load(x_ptr + _at(token, head, cols, length, x_b, x_t, x_h), mask=live, other=0.0).to(tl.float32)
    if HAS_SCALE:
        x = x * tl.load(scale_ptr + head * D + cols)[None, :]
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    y = (x * tl.minimum(threshold / (norm + 1e-6), 1.0)[:, None]).to(out_ptr.dtype.element_ty)
    if HAS_TAU:
        tau = tl.load(tau_ptr + token, mask=token < tokens, other=0.0)
        y = (y.to(tl.float32) * tau[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + _at(token, head, cols, length, out_b, out_t, out_h), y, mask=live)


@triton.jit
def _bwd_kernel(
    grad_ptr, x_ptr, scale_ptr, tau_ptr, dx_ptr, dscale_ptr, tokens, heads, threshold, length,
    g_b, g_t, g_h, x_b, x_t, x_h, dx_b, dx_t, dx_h,
    D: tl.constexpr, ROWS: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr,
):  # fmt: skip
    # With s = x * scale, n = |s|, c = min(1, T / (n + e)) and y = c * s: where clipped, ds = c * g - s * c * (g . s) / ((n + e) * n).
    head, block = tl.program_id(0), tl.program_id(1)
    token = block * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, D)
    live = (token < tokens)[:, None]
    g = tl.load(grad_ptr + _at(token, head, cols, length, g_b, g_t, g_h), mask=live, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + _at(token, head, cols, length, x_b, x_t, x_h), mask=live, other=0.0).to(tl.float32)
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
    tl.store(
        dx_ptr + _at(token, head, cols, length, dx_b, dx_t, dx_h), ds.to(dx_ptr.dtype.element_ty), mask=live
    )


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, scale, tau):
        ctx.save_for_backward(x, scale, tau)
        ctx.threshold = threshold
        x, x_at = _addressed(x)
        heads, width = x.shape[-2:]
        tokens = x.numel() // (heads * width)
        if uses_lean_copies() and x.dim() == 4:
            # Heads first in memory: the caller's transpose to [B, H, L, D] is then contiguous, and attention reads it
            # without a copy.
            out = x.new_empty(x.shape[0], heads, x.shape[1], width).transpose(1, 2)
        else:
            out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        out, out_at = _addressed(out)
        _fwd_kernel[(heads, triton.cdiv(tokens, _rows(width)))](
            x, scale, _flat(tau), out, tokens, heads, threshold, x_at[0], *x_at[1:], *out_at[1:], D=width,
            ROWS=_rows(width), HAS_SCALE=scale is not None, HAS_TAU=tau is not None,
        )  # fmt: skip
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, scale, tau = ctx.saved_tensors
        grad, grad_at = _addressed(grad)
        x, x_at = _addressed(x)
        heads, width = x.shape[-2:]
        tokens, rows = x.numel() // (heads * width), _rows(width)
        blocks = triton.cdiv(tokens, rows)
        dx, dx_at = _addressed(torch.empty(x.shape, device=x.device, dtype=x.dtype))
        partial = None if scale is None else torch.empty(blocks, heads, width, device=x.device, dtype=torch.float32)
        _bwd_kernel[(heads, blocks)](
            grad, x, scale, _flat(tau), dx, partial, tokens, heads, ctx.threshold, x_at[0], *grad_at[1:], *x_at[1:],
            *dx_at[1:], D=width, ROWS=rows, HAS_SCALE=scale is not None, HAS_TAU=tau is not None,
        )  # fmt: skip
        if scale is None or (uses_fewer_kernels() and not ctx.needs_input_grad[2]):
            return dx, None, None, None
        return dx, None, partial.sum(0).to(scale.dtype), None


def l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None, tau: torch.Tensor | None = None):
    """``x`` ``[..., heads, width]`` with its ``scale`` ``[heads, width]`` applied, every head vector shrunk to norm
    ``threshold`` if longer, rounded to ``x.dtype``, then times ``tau`` ``[...]`` (per token) and rounded again, as
    ``Inkling2LoopL2Clip`` / ``ScaledL2Clip`` / ``LogScaledL2Clip`` compute it. Gradients to ``x`` and ``scale``."""
    return _L2Clip.apply(x, threshold, scale, None if tau is None else tau.expand(x.shape[:-2]))
