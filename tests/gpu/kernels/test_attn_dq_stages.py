#!/usr/bin/env python
"""``HALO_ATTN_DQ_STAGES`` at 1 and unset (auto; the query-gradient kernel's tile at one pipeline stage) gives the output and every gradient bit
for bit as the default stages, on sliding-window layers and on full (non-window) layers, packed and padded."""

import os

import torch

from halo.models.attention.inkling2_relative_flex import inkling2_relative_flex_attention
from tests.common.harness import gpu_test_main, record_check

# (batch, heads, kv heads, length, head_dim, extent, window, document lengths, left padding on the last row)
CASES = (
    (1, 8, 2, 4096, 64, 1024, 1024, (4096,), 0),
    (1, 8, 2, 4096, 64, 4096, None, (4096,), 0),
    (2, 8, 2, 1500, 64, 1500, None, (700, 800), 0),
    (2, 8, 2, 1500, 64, 512, 512, (700, 800), 100),
    (1, 8, 2, 9000, 64, 1024, 1024, (9000,), 0),  # over 8192 tokens: the default keeps two stages
)


def _run(case, stages):
    batch, heads, kv_heads, length, dim, extent, window, documents, left_pad = case
    gen = torch.Generator("cuda").manual_seed(3)

    def draw(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16).requires_grad_()

    q, k, v = draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)
    sinks, bias = draw(batch, heads, length, 1), draw(batch, heads, length, extent)
    positions = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0).cuda()
    padding = None
    if left_pad:
        padding = torch.ones(batch, length, dtype=torch.long, device="cuda")
        padding[-1, :left_pad] = 0
    cotangent = torch.randn(batch, length, heads, dim, generator=gen, device="cuda", dtype=torch.bfloat16)
    os.environ["HALO_INKLING2_FUSED"] = "1"
    if stages is None:  # the default: one stage up to 8192 tokens, else two
        os.environ.pop("HALO_ATTN_DQ_STAGES", None)
    else:
        os.environ["HALO_ATTN_DQ_STAGES"] = str(stages)
    out, _ = inkling2_relative_flex_attention(
        None,
        q,
        k,
        v,
        padding,
        dim**-0.5,
        sliding_window=window,
        position_bias=bias,
        sinks=sinks,
        position_ids=positions,
    )
    return (out, *torch.autograd.grad((out * cotangent).sum(), (q, k, v, bias, sinks)))


def _same(case):
    base = _run(case, 0)
    bad = [
        f"{n} at {stages} stages"
        for stages in (1, None)
        for n, a, b in zip(("out", "dq", "dk", "dv", "dbias", "dsinks"), base, _run(case, stages), strict=True)
        if not torch.equal(a, b)
    ]
    assert not bad, f"differ at {case}: {bad}"


@gpu_test_main(prefix="attn_dq_stages")
def run(ctx):
    checks = {}
    try:
        for case in CASES:
            record_check(checks, f"bit_equal_{case}", lambda c=case: _same(c))
    finally:
        os.environ.pop("HALO_ATTN_DQ_STAGES", None)
    return {"checks": checks}


if __name__ == "__main__":
    run()
