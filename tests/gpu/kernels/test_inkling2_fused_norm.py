#!/usr/bin/env python
"""``HALO_INKLING2_FUSED_NORM``'s Triton norm against an fp64 copy of the eager norm, forward and backward, at the Mini
row width and widths off the tile, then the block residual with the flag on and off, and the norm's time against eager's
on one 4k-token stack (the number the flag is for)."""

import os
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels.unweighted_rms_norm import unweighted_rms_norm
from halo.models.families.inkling2 import _block_attention_residual_forward, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

KNOB = "HALO_INKLING2_FUSED_NORM"
# Mini's width, one off the power of two, one under it, and one past the tile's cap, which runs the torch form.
WIDTHS = (2304, 300, 1100, 20000)
# The kernel against fp64 may lose no more than the eager fp32 norm does, with this floor.
FLOOR = 2e-6


def _timed(fn, repeats: int = 20) -> float:
    fn()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / repeats


def _vjp(norm, x):
    x = x.detach().clone().requires_grad_()
    out = norm(x)
    out.backward(torch.linspace(-1, 1, x.shape[-1], device=x.device, dtype=out.dtype).expand_as(out))
    return out.detach(), x.grad


def test_kernel_matches_fp64(dtype, width):
    x = torch.randn(3, 5, 6, width, device="cuda", dtype=dtype)
    x[0, 0] = 0
    eager = loop_modeling.Inkling2LoopUnweightedRMSNorm()
    want = _vjp(lambda t: eager(t.double()), x)
    stock = _vjp(lambda t: eager(t.float()), x)
    got = _vjp(lambda t: unweighted_rms_norm(t, eager.eps, torch.float32), x)
    for g, s, w in zip(got, stock, want, strict=True):
        bound = max(FLOOR if dtype == torch.float32 else 2e-3, 1.5 * fro_rel_err(s, w))
        assert fro_rel_err(g, w) <= bound, (dtype, width, fro_rel_err(g, w), bound)


def test_block_residual_flag_on_equals_off():
    config = SimpleNamespace(hidden_size=2304, _attn_implementation="eager")
    module = loop_modeling.Inkling2LoopBlockAttentionResidual(config).cuda()
    torch.nn.init.normal_(module.query, std=1.0)
    blocks = torch.randn(1, 512, 4, 2304, device="cuda", dtype=torch.bfloat16)
    partial = torch.randn(1, 512, 2304, device="cuda", dtype=torch.float32, requires_grad=True)
    results = []
    for value in ("0", "1"):
        os.environ[KNOB] = value
        partial.grad = None
        out = _block_attention_residual_forward(module, blocks, partial)[0]
        out.square().sum().backward()
        results.append((out.detach(), partial.grad.clone()))
    for got, want in zip(*results[::-1], strict=True):
        assert fro_rel_err(got, want) < 1e-5


def run_timing() -> dict:
    x = torch.randn(4096, 6, 2304, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    eager = loop_modeling.Inkling2LoopUnweightedRMSNorm()
    fused = lambda: unweighted_rms_norm(x, eager.eps, torch.float32)  # noqa: E731
    stock = lambda: eager(x.float())  # noqa: E731
    return {
        "eager_fwd_bwd_ms": _timed(lambda: stock().sum().backward()),
        "fused_fwd_bwd_ms": _timed(lambda: fused().sum().backward()),
        "eager_fwd_ms": _timed(stock),
        "fused_fwd_ms": _timed(fused),
    }


@gpu_test_main(exact_world_size=1, prefix="inkling2_fused_norm", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        for width in WIDTHS:
            record_check(checks, f"fp64[{dtype},{width}]", lambda: test_kernel_matches_fp64(dtype, width))
    record_check(checks, "block_residual_flag", test_block_residual_flag_on_equals_off)
    return {"checks": checks, "metrics": run_timing()}


if __name__ == "__main__":
    run()
