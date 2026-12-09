"""Inkling 2's fp32 router logits on the tensor cores (``HALO_ROUTER_TC``, default 0 = off).

Today the router upcasts its bf16 input and bf16 weight and runs an fp32 CUDA-core GEMM. A product of two bf16 values
is exact in fp32, so a bf16 tensor-core GEMM accumulating in fp32 computes the same products with the same fp32
accumulation; only the order of the fp32 sums differs (so a near-tie in top-k can pick another expert).

- ``1``: forward ``torch.mm(x, w.t(), out_dtype=float32)`` (bf16 operands as stored, fp32 result); the backward is
  today's: ``(g @ w.float())`` in fp32, cast to the input dtype, as autograd of ``F.linear(x.float(), w.float())``.

Only taken for CUDA bf16 input and bf16 weight; anything else runs today's fp32 path."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_int


def router_tc_mode() -> int:
    """``HALO_ROUTER_TC`` read at call time: 0 (off), 1 (forward on the tensor cores)."""
    mode = env_int("HALO_ROUTER_TC", 0)
    return mode if mode in (0, 1) else 0


def router_logits_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Today's router logits: both operands upcast, fp32 GEMM."""
    return F.linear(x.float(), weight.float())


def router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """fp32 ``x @ weight.T`` under the ``HALO_ROUTER_TC`` mode; today's path where the mode is 0 or not applicable."""
    mode = router_tc_mode()
    if mode == 0 or not (x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16):
        return router_logits_fp32(x, weight)
    return _RouterLogitsTC.apply(x, weight)


class _RouterLogitsTC(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        logits = torch.mm(flat, weight.t(), out_dtype=torch.float32)
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.save_for_backward(x if weight.requires_grad else None, weight)
        return logits.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1])
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = g.mm(weight.float()).to(ctx.x_dtype).view(ctx.x_shape)
        if ctx.needs_input_grad[1]:  # today's: fp32 grad of weight.float(), cast back to the weight dtype
            grad_w = g.t().mm(x.reshape(-1, x.shape[-1]).float()).to(weight.dtype)
        return grad_x, grad_w
