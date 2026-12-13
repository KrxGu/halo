#!/usr/bin/env python
"""Inkling 2's tensor-core router (``HALO_ROUTER_TC``) against an fp64 product and today's fp32 router at Mini's
width: logits no further from fp64 than today's, the input gradient as today's (mode 2: within one bf16 rounding), and the top-k choices it flips."""

import os

import torch

from halo.kernels.router_tc import router_logits, router_logits_fp32
from tests.common.harness import gpu_test_main, record_check

WIDTH = 2304
EXPERTS = (256, 384, 72)
ROWS = 4096
TOP_K = 8


def _inputs(experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(experts)
    x = torch.randn(ROWS, WIDTH, device="cuda", generator=gen).to(torch.bfloat16)
    w = (torch.randn(experts, WIDTH, device="cuda", generator=gen) * WIDTH**-0.5).to(torch.bfloat16)
    g = torch.randn(ROWS, experts, device="cuda", generator=gen) * 1e-3
    return x, w, g


def _run(fn, x, w, g) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.clone().requires_grad_()
    logits = fn(x, w)
    logits.backward(g)
    return logits.detach(), x.grad


def test_logits_and_gradient(mode: str, experts: int) -> None:
    x, w, g = _inputs(experts)
    exact = x.double() @ w.double().t()
    base_logits, base_grad = _run(router_logits_fp32, x, w, g)
    os.environ["HALO_ROUTER_TC"] = mode
    try:
        logits, grad = _run(router_logits, x, w, g)
    finally:
        os.environ.pop("HALO_ROUTER_TC")
    assert logits.dtype == torch.float32 and grad.dtype == torch.bfloat16
    err, base_err = (logits.double() - exact).abs().max().item(), (base_logits.double() - exact).abs().max().item()
    # Same products, fp32 sums in another order: the same error scale as today's (fp32, K = 2304).
    assert err <= 4 * base_err + 1e-6, f"logits off fp64 by {err} (today {base_err})"
    if mode == "1":
        assert torch.equal(grad, base_grad), "mode 1 keeps today's input gradient"
    else:  # the exact split: one bf16 rounding of the same fp32-accumulated sum, so ties apart equal to today's
        differ = (grad != base_grad).float().mean().item()
        assert differ < 0.02, f"{differ:.4f} of the mode-2 input gradient differs from today's"
        # Elementwise relative bounds fail where the sum cancels to near zero: there the fp32 order error is relative
        # to |g| @ |w|, not to the result. Bound the error beyond one bf16 rounding of the fp64 product by the fp32
        # sum's (experts * 2^-24 of |g| @ |w|), and no worse than today's.
        exact_grad = g.double() @ w.double()
        scale = (g.abs().double() @ w.abs().double()).clamp_min(1e-30)

        def beyond(t):
            return (((t.double() - exact_grad).abs() - exact_grad.abs() * 2.0**-8).clamp_min(0) / scale).max().item()

        got, today = beyond(grad), beyond(base_grad)
        assert got <= max(2 * today, experts * 2.0**-24), (
            f"mode-2 grad error {got} beyond one rounding (today {today})"
        )
    flipped = torch.topk(logits, TOP_K).indices.sort().values != torch.topk(base_logits, TOP_K).indices.sort().values
    assert flipped.any(-1).float().mean().item() < 0.01, "more than 1% of rows changed their experts"


@gpu_test_main(exact_world_size=1, prefix="router_tc", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for mode in ("1", "2"):
        for experts in EXPERTS:
            record_check(checks, f"mode{mode}[{experts}]", lambda: test_logits_and_gradient(mode, experts))
    return {"checks": checks}


if __name__ == "__main__":
    run()
