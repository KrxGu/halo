#!/usr/bin/env python
"""``HALO_ATTN_V2`` (default on; the Triton TMA / warp-specialized attention) against the default kernels: the output and every gradient
(q, k, v, the logits' states) agree to bf16 accumulation-order noise, on window layers (v2 forward and backward), a full
layer (v2 forward, default backward) and ragged lengths (default fallback). Not bit-equal, so the bound is a relative L2 gap."""

import os

import torch

from halo.kernels import relative_attention as ra
from halo.models.attention.inkling2_relative_flex import _row_reach
from tests.common.harness import gpu_test_main, record_check

H, KV, D, E, R = 24, 8, 128, 1024, 16
# (batch, length, window (0 = full layer), heads, kv heads): length a multiple of 128 takes the v2 backward on window layers
SHAPES = (
    (1, 1024, 256, 24, 8),
    (2, 2048, 1024, 24, 8),
    (1, 4096, 1024, 24, 8),
    (2, 1000, 0, 24, 8),
    (2, 777, 300, 8, 8),
    (1, 2048, 0, 24, 8),
    (1, 4096, 0, 24, 8),
    (2, 8192, 0, 24, 8),
)
REL_BOUND = 5e-4


def _inputs(batch, length, window, heads, kv, seed):
    dev, dt = torch.device("cuda"), torch.bfloat16
    g = torch.Generator(dev).manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device=dev, dtype=dt, generator=g)  # noqa: E731
    pos = torch.zeros(batch, length, dtype=torch.long)
    valid = torch.ones(batch, length, dtype=torch.long)
    cap = length - max(length // 25, 1)
    for b in range(batch):
        at = 0
        while at < cap:
            n = min(int(torch.randint(max(min(300, cap // 3), 1), max(length // 2, 2), (1,))), cap - at)
            pos[b, at : at + n] = torch.arange(n)
            at += n
        pos[b, cap:] = torch.arange(length - cap)
        valid[b, cap:] = 0
    d = {
        "q": rnd(batch, heads, length, D),
        "k": rnd(batch, kv, length, D),
        "v": rnd(batch, kv, length, D),
        "states": rnd(batch, length, heads, R),
        "proj": rnd(R, E) * 0.1,
        "sinks": rnd(batch, heads, length, 1),
        "gout": rnd(batch, length, heads, D),
        "window": window,
    }
    d["reach"] = _row_reach(pos.to(dev), valid.to(dev), window or None, batch, length)
    return d


def _run(d, v2):
    os.environ["HALO_ATTN_V2"] = "1" if v2 else "0"
    ra._logits_tables.clear()
    q, k, v, st = (d[n].detach().clone().requires_grad_() for n in ("q", "k", "v", "states"))
    first, last, vld = d["reach"]
    logits = ra.skewed_relative_logits(st, d["proj"])
    out = ra.RelativeAttention.apply(
        q, k, v, logits, d["sinks"], first, last, vld, D**-0.5, None, E, None, d["window"] or None
    )
    out.backward(d["gout"])
    return {"out": out.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad, "dstates": st.grad}


def _close(shape, seed):
    d = _inputs(*shape, seed)
    try:
        ref, new = _run(d, False), _run(d, True)
    finally:
        os.environ.pop("HALO_ATTN_V2", None)
    for name in ref:
        a, b = new[name].float(), ref[name].float()
        assert torch.isfinite(a).all(), f"{name} not finite at {shape}"
        rel = ((a - b).norm() / b.norm().clamp(min=1e-12)).item()
        assert rel < REL_BOUND, f"{name} relative gap {rel:.2e} at {shape}"


@gpu_test_main(prefix="attn_v2")
def run(ctx):
    checks = {}
    for i, shape in enumerate(SHAPES):
        record_check(checks, f"close_{shape}", lambda: _close(shape, i))
    return {"checks": checks}


if __name__ == "__main__":
    run()
