"""``HALO_LORA_FUSED``: the fused LoRA linear (:class:`_FusedLoraLinear`) gives PEFT's output and gradients, exactly in
fp64 up to summation order and within bf16 rounding in bf16, with the forward fused (``HALO_LORA_FUSED_FWD=1``) or
PEFT's (the default); and the switch is on by default with the forward unfused."""

import pytest
import torch

from halo.models.peft_adapters import _FusedLoraLinear, uses_fused_lora

pytestmark = pytest.mark.cpu


def _inputs(dtype, tokens=37, d_in=24, d_out=40, rank=4):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, tokens, d_in, generator=g).to(dtype).requires_grad_()
    w = torch.randn(d_out, d_in, generator=g).div(d_in**0.5).to(dtype)
    a = torch.randn(rank, d_in, generator=g).div(d_in**0.5).to(dtype).requires_grad_()
    b = torch.randn(d_out, rank, generator=g).to(dtype).requires_grad_()
    dy = torch.randn(2, tokens, d_out, generator=g).to(dtype)
    return x, w, a, b, dy


def _run(fused, x, w, a, b, dy, scaling):
    x, a, b = (t.detach().clone().requires_grad_() for t in (x, a, b))
    if fused:
        y = _FusedLoraLinear.apply(x, w, a, b, scaling)
    else:
        y = torch.add(
            torch.nn.functional.linear(x, w),
            torch.nn.functional.linear(torch.nn.functional.linear(x, a), b),
            alpha=scaling,
        )
    y.backward(dy)
    return y, x.grad, a.grad, b.grad


@pytest.fixture(params=["0", "1"], autouse=True)
def fused_fwd(request, monkeypatch):
    monkeypatch.setenv("HALO_LORA_FUSED_FWD", request.param)
    return request.param


@pytest.mark.parametrize("scaling", [2.0, 0.75])
def test_fused_matches_unfused_fp64(scaling):
    args = _inputs(torch.float64)
    for want, got in zip(_run(False, *args, scaling), _run(True, *args, scaling), strict=False):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


def test_fused_matches_unfused_bf16():
    args = _inputs(torch.bfloat16)
    ref = _run(False, *(t.double() for t in args), 2.0)
    for want, got, ref_t in zip(_run(False, *args, 2.0), _run(True, *args, 2.0), ref, strict=False):
        assert got.dtype == torch.bfloat16
        # The fused sums round once, so they sit no farther from fp64 than the unfused ones, plus a bf16 ulp.
        scale = ref_t.abs().max()
        assert (got.double() - ref_t).abs().max() <= (want.double() - ref_t).abs().max() + scale * 2**-8


def test_no_input_grad_when_x_frozen():
    x, w, a, b, dy = _inputs(torch.float32)
    a = a.detach().requires_grad_()
    y = _FusedLoraLinear.apply(x.detach(), w, a, b.detach(), 2.0)
    y.backward(dy)
    assert a.grad is not None


def test_switch_on_by_default_with_the_forward_unfused(monkeypatch):
    monkeypatch.delenv("HALO_LORA_FUSED", raising=False)
    monkeypatch.delenv("HALO_LORA_FUSED_FWD", raising=False)
    assert uses_fused_lora()
    x, w, a, b, _ = _inputs(torch.bfloat16)
    x2 = x.detach().reshape(-1, x.shape[-1])
    peft = torch.add(torch.mm(x2, w.t()), torch.mm(torch.mm(x2, a.detach().t()), b.detach().t()), alpha=2.0)
    assert torch.equal(_FusedLoraLinear.apply(x, w, a, b, 2.0).reshape(peft.shape), peft)  # PEFT's forward bits
    monkeypatch.setenv("HALO_LORA_FUSED", "0")
    assert not uses_fused_lora()
