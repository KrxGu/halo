"""``inkling2_relative_flex_attention`` on its Triton kernels, as Triton's interpreter runs them on CPU, against the dense
eager computation it stands for: outputs and the gradients of the queries, keys, values, relative logits and sinks, on
packed, windowed and left-padded rows. Imported only by a process that set ``TRITON_INTERPRET=1`` before Triton loaded."""

import os

import torch

from halo.models.attention.inkling2_relative_flex import inkling2_relative_flex_attention

# (batch, heads, kv heads, length, head_dim, extent, window, document lengths, left padding on the last row)
_CASES = (
    (1, 2, 2, 40, 16, 16, None, (40,), 0),
    (2, 4, 2, 45, 16, 12, 20, (45,), 0),
    (2, 4, 2, 45, 16, 40, None, (17, 28), 0),
    (2, 2, 1, 37, 16, 8, 9, (20, 17), 11),
)
_TILES = ("fwd=16x16x4x1,bwd=16x16x4x1", "fwd=32x16x4x1,bwd=16x32x4x1")


def _dense(q, k, v, bias, sinks, position_ids, padding, window, scale):
    batch, heads, length, _ = q.shape
    index = torch.arange(length)
    documents = (position_ids.expand(batch, -1) == 0).cumsum(-1)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding is not None:
        keep = keep & padding.bool()[:, None, :]
    distance = index[:, None] - index[None, :]
    extent = bias.shape[-1]
    gathered = bias.gather(-1, distance.clamp(0, extent - 1).expand(batch, heads, -1, -1))
    gathered = gathered.masked_fill((distance < 0) | (distance >= extent), 0.0)
    keys, values = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (k, v))
    scores = (q @ keys.transpose(-1, -2) * scale + gathered).masked_fill(~keep[:, None], float("-inf"))
    logits = torch.cat([scores, sinks], dim=-1)
    weights = torch.softmax(logits, dim=-1)[..., :-1]
    return (weights @ values).transpose(1, 2)


def interpreted_attention_findings() -> list[str]:
    findings = []
    for tiles in _TILES:
        os.environ["HALO_INKLING2_TRITON_TILES"] = tiles
        for case in _CASES:
            batch, heads, kv_heads, length, dim, extent, window, documents, left_pad = case
            generator = torch.Generator().manual_seed(7)

            def draw(*shape):
                return torch.randn(shape, generator=generator, dtype=torch.float32).requires_grad_()

            q, k, v = draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)
            bias, sinks = draw(batch, heads, length, extent), draw(batch, heads, length, 1)
            position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
            padding = None
            if left_pad:
                padding = torch.ones(batch, length, dtype=torch.long)
                padding[-1, :left_pad] = 0
            cotangent = torch.randn(batch, length, heads, dim, generator=generator)
            scale = dim**-0.5
            os.environ["HALO_INKLING2_TRITON_ATTN"] = "1"
            out, _ = inkling2_relative_flex_attention(
                None, q, k, v, padding, scale, sliding_window=window, position_bias=bias, sinks=sinks,
                position_ids=position_ids,
            )  # fmt: skip
            got = torch.autograd.grad((out * cotangent).sum(), (q, k, v, bias, sinks))
            expected_out = _dense(q, k, v, bias, sinks, position_ids, padding, window, scale)
            want = torch.autograd.grad((expected_out * cotangent).sum(), (q, k, v, bias, sinks))
            for name, a, b in zip(("out", "dq", "dk", "dv", "dbias", "dsinks"), (out, *got), (expected_out, *want)):
                gap = ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()
                if gap > 2e-4:
                    findings.append(f"{name} off by {gap:.2e} at {case}, tiles {tiles}")
    return findings
