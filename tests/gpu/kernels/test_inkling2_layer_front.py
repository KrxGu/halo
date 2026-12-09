"""``halo.kernels.inkling2_layer_front`` against the chain it replaces (gate mix, torch's ``F.rms_norm``, bf16 cast),
forward and every gradient, bit for bit, on the real width."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.inkling2_layer_front import gate_norm_cast, norm_cast
from halo.kernels.inkling2_message_gate import gate_mix

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
WIDTH, EPS = 2304, 1e-6


def _inputs(rows: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, scale=1.0: torch.randn(*s, device="cuda", generator=gen) * scale  # noqa: E731
    weight = (1 + 0.2 * r(WIDTH)).bfloat16()
    return r(rows, WIDTH, scale=3), r(rows, WIDTH, scale=2), r(rows, WIDTH).bfloat16(), r(rows, WIDTH).bfloat16(), weight


def _reference_norm_cast(x, weight, dtype):
    return F.rms_norm(x, (WIDTH,), weight.float(), EPS).to(dtype)


@pytest.mark.parametrize("rows", [1, 7, 300])
def test_gate_norm_cast_equals_the_chain(rows):
    h, m, f, g, w = _inputs(rows)
    grad = torch.randn(rows, WIDTH, device="cuda").bfloat16()
    want_in = [t.clone().requires_grad_() for t in (h, m, f, g)]
    got_in = [t.clone().requires_grad_() for t in (h, m, f, g)]
    want = _reference_norm_cast(gate_mix(*want_in), w, torch.bfloat16)
    want.backward(grad)
    got = gate_norm_cast(*got_in, w, EPS, torch.bfloat16)
    got.backward(grad)
    assert torch.equal(got, want)
    for a, b in zip(got_in, want_in, strict=True):
        assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("copies", [1, 3])
def test_norm_cast_equals_the_chain(copies):
    h, _, _, _, w = _inputs(300)
    grads = [torch.randn(300, WIDTH, device="cuda").bfloat16() for _ in range(copies)]
    want_x = h.clone().requires_grad_()
    normed = F.rms_norm(want_x, (WIDTH,), w.float(), EPS)
    outs = [normed.to(torch.bfloat16) for _ in range(copies)]
    # autograd runs the last cast's backward first, so the fp32 sum is (g_last + ...) + g_first
    for o, g in zip(reversed(outs), reversed(grads), strict=True):
        pass
    torch.autograd.backward(outs, grads)
    got_x = h.clone().requires_grad_()
    got = norm_cast(got_x, w, EPS, torch.bfloat16, copies)
    torch.autograd.backward(list(got), grads)
    for a, b in zip(got, outs, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(got_x.grad, want_x.grad)
