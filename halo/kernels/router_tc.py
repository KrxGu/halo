"""Inkling 2's fp32 router logits on the tensor cores (``HALO_ROUTER_TC``, default 2; ``0`` turns it off).

Today the router upcasts its bf16 input and bf16 weight and runs an fp32 CUDA-core GEMM. A product of two bf16 values
is exact in fp32, so a bf16 tensor-core GEMM accumulating in fp32 computes the same products with the same fp32
accumulation; only the order of the fp32 sums differs (so a near-tie in top-k can pick another expert).

- ``1``: forward ``torch.mm(x, w.t(), out_dtype=float32)`` (bf16 operands as stored, fp32 result); the backward is
  today's: ``(g @ w.float())`` in fp32, cast to the input dtype, as autograd of ``F.linear(x.float(), w.float())``.
- ``2``: as 1, and the input gradient as one Triton kernel. The fp32 incoming gradient ``g`` is split exactly into
  three bf16 parts, ``g = hi + mid + lo`` (8 + 8 + 8 significand bits = fp32's 24, no rounding), each part times the
  bf16 weight on the tensor cores (exact products), accumulated in fp32, rounded once to bf16 at the store: the same
  values as today's fp32 GEMM then cast, summed in another order, without the fp32 [tokens, hidden] intermediate.

Only taken for CUDA bf16 input and bf16 weight; anything else runs today's fp32 path."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_int


def router_tc_mode() -> int:
    """``HALO_ROUTER_TC`` read at call time: 0 (off), 1 (forward on the tensor cores), 2 (the default: and the
    exact-split input-gradient kernel). Any other value is off."""
    mode = env_int("HALO_ROUTER_TC", 2)
    return mode if mode in (0, 1, 2) else 0


@triton.jit
def _split_grad_kernel(
    g_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_gm,
    stride_wk,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MMA_DTYPE: tl.constexpr,
):
    """``out[M, N] = bf16(g[M, K] @ w[K, N])`` with ``g`` fp32 split exactly into three bf16 parts, fp32 accumulation.
    ``MMA_DTYPE`` is bf16 on a GPU; the interpreter multiplies bf16 bit patterns as integers, so there the parts are
    bf16 values held in fp32."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + rk
        g = tl.load(
            g_ptr + rm[:, None] * stride_gm + kk[None, :], mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0
        )
        w = tl.load(
            w_ptr + kk[:, None] * stride_wk + rn[None, :], mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0
        )
        w = w.to(MMA_DTYPE)
        hi = g.to(tl.bfloat16).to(tl.float32)
        r = g - hi  # exact: hi is g's nearest bf16
        mid = r.to(tl.bfloat16).to(tl.float32)
        lo = r - mid  # exact, and a bf16 value: what is left has at most 8 significant bits
        acc = tl.dot(hi.to(MMA_DTYPE), w, acc)
        acc = tl.dot(mid.to(MMA_DTYPE), w, acc)
        acc = tl.dot(lo.to(MMA_DTYPE), w, acc)
    # Round to nearest even on the bits, as torch's cast does, the same on a GPU and in the interpreter (which
    # truncates a plain cast; the split above stays exact under either rounding).
    bits = acc.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    rounded = tl.where(acc != acc, 0x7FC0, rounded)
    tl.store(
        out_ptr + rm[:, None] * stride_om + rn[None, :],
        rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages); the bench may swap it.
SPLIT_CONFIG = [128, 128, 64, 8, 3]


def split_grad_input(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``(g @ weight.float()).to(bf16)`` for fp32 ``g`` [M, K] and bf16 ``weight`` [K, N] via the exact split (CPU:
    the interpreter, with ``weight`` as bf16 values held in fp32)."""
    g = g.contiguous()
    weight = weight.contiguous()
    M, K = g.shape
    N = weight.shape[1]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=g.device)
    bm, bn, bk, warps, stages = SPLIT_CONFIG
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _split_grad_kernel[grid](
        g,
        weight,
        out,
        M,
        N,
        K,
        g.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        MMA_DTYPE=tl.bfloat16 if g.is_cuda else tl.float32,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def router_logits_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Today's router logits: both operands upcast, fp32 GEMM."""
    return F.linear(x.float(), weight.float())


def router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """fp32 ``x @ weight.T`` under the ``HALO_ROUTER_TC`` mode; today's path where the mode is 0 or not applicable."""
    mode = router_tc_mode()
    if mode == 0 or not (x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16):
        return router_logits_fp32(x, weight)
    return _RouterLogitsTC.apply(x, weight, mode == 2)


class _RouterLogitsTC(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, split_grad: bool) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        logits = torch.mm(flat, weight.t(), out_dtype=torch.float32)
        ctx.split_grad = split_grad
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.save_for_backward(x if weight.requires_grad else None, weight)
        return logits.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1])
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = split_grad_input(g, weight) if ctx.split_grad else g.mm(weight.float()).to(ctx.x_dtype)
            grad_x = grad_x.view(ctx.x_shape)
        if ctx.needs_input_grad[1]:  # today's: fp32 grad of weight.float(), cast back to the weight dtype
            grad_w = g.t().mm(x.reshape(-1, x.shape[-1]).float()).to(weight.dtype)
        return grad_x, grad_w, None
