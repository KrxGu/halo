#!/usr/bin/env python
"""``HALO_FAST_ATTN_LOGITS`` makes the skewed relative logits and the states' gradient bit for bit as the default kernels
make them, at the default launch (one token a program) and at the other launch shapes."""

import os

import torch

from halo.kernels.relative_attention import skewed_relative_logits
from tests.common.harness import gpu_test_main, record_check

# (batch, length, heads, d_rel, extent): window-1024 layers at the real heads, a ragged length, a short row.
SHAPES = ((1, 1024, 32, 16, 1024), (2, 777, 16, 16, 300), (1, 130, 8, 32, 129), (3, 2048, 32, 16, 1024))
LAUNCHES = ({}, {"HALO_FAST_ATTN_LOGITS_TOK": "4"}, {"HALO_FAST_ATTN_LOGITS_COLS": "64"})
_KNOBS = (
    "HALO_FAST_ATTN_LOGITS",
    "HALO_FAST_ATTN_LOGITS_TOK",
    "HALO_FAST_ATTN_LOGITS_COLS",
    "HALO_FAST_ATTN_LOGITS_WARPS",
)


def _run(shape, env):
    batch, length, heads, d_rel, extent = shape
    gen = torch.Generator("cuda").manual_seed(0)
    states = torch.randn(batch, length, heads, d_rel, device="cuda", dtype=torch.bfloat16, generator=gen)
    states.requires_grad_()
    proj = torch.randn(d_rel, extent, device="cuda", dtype=torch.bfloat16, generator=gen)
    for name in _KNOBS:
        os.environ.pop(name, None)
    os.environ.update({"HALO_FAST_ATTN_LOGITS": "0", **env})
    out = skewed_relative_logits(states, proj)
    grad = torch.randn(out.shape, device="cuda", dtype=out.dtype, generator=gen)
    out.backward(grad)
    return out.detach(), states.grad


def _same(shape, env):
    ref_out, ref_grad = _run(shape, {})  # HALO_FAST_ATTN_LOGITS=0: the default kernels
    out, grad = _run(shape, {"HALO_FAST_ATTN_LOGITS": "1", **env})
    assert torch.equal(ref_out, out), f"logits differ at {shape} {env}"
    assert torch.equal(ref_grad, grad), f"states gradient differs at {shape} {env}"


@gpu_test_main(prefix="fast_attn_logits")
def run(ctx):
    checks = {}
    try:
        for shape in SHAPES:
            for env in LAUNCHES:
                record_check(checks, f"bit_equal_{shape}_{env}", lambda: _same(shape, env))
    finally:
        for name in _KNOBS:
            os.environ.pop(name, None)
    return {"checks": checks}


if __name__ == "__main__":
    run()
