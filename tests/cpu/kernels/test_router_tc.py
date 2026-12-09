#!/usr/bin/env python
"""Inkling 2's tensor-core router (``halo/kernels/router_tc.py``): the switch's dispatch, and the exact-split input
gradient kernel under Triton's interpreter in a fresh process against an fp64 reference. The cuBLAS forward and the
CUDA build are checked on the GPU."""

import pytest
import torch

from halo.kernels.router_tc import router_logits, router_logits_fp32, router_tc_mode
from tests.common.repo import probe_findings

_MARKER = "ROUTER_TC_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import router_tc

findings = []
router_tc.SPLIT_CONFIG[:] = [16, 16, 16, 1, 1]  # several tiles, ragged edges in every dimension
gen = torch.Generator().manual_seed(0)
rows, experts, width = 37, 40, 50
# Gradients spanning many binades, so the mid and lo parts carry bits the hi part drops.
g = torch.randn(rows, experts, generator=gen) * torch.exp2(torch.randint(-20, 4, (rows, experts), generator=gen).float())
# bf16 values held in fp32: the interpreter's tl.dot cannot take bf16.
w = (torch.randn(experts, width, generator=gen) * 0.05).to(torch.bfloat16).float()
out = router_tc.split_grad_input(g, w)
exact = g.double() @ w.double()
if out.dtype != torch.bfloat16 or out.shape != (rows, width):
    findings.append(f"out {out.dtype} {tuple(out.shape)}")
else:
    # One rounding of the exact sum: equal to bf16(exact) except where the fp32 sum order lands across a tie.
    ref = exact.to(torch.bfloat16)
    mismatched = (out != ref).float().mean().item()
    if mismatched > 0.01:
        findings.append(f"{mismatched:.3f} of entries differ from bf16(exact)")
    # Dropping the lo or mid part would leave errors of 2^-8..2^-16 relative to |g| @ |w|; allow only bf16 rounding.
    scale = g.abs().double() @ w.abs().double()
    err = ((out.double() - exact).abs() - exact.abs() * 2.0**-8).clamp_min(0) / scale.clamp_min(1e-30)
    if err.max().item() > 1e-6:
        findings.append(f"error beyond one bf16 rounding: {err.max().item()}")
# Identity weight: the three parts must reassemble g exactly before the one rounding.
eye = torch.eye(experts)
if not torch.equal(router_tc.split_grad_input(g, eye), g.to(torch.bfloat16)):
    findings.append("identity weight does not give bf16(g)")
print(MARKER + "|".join(findings))
"""


def test_the_split_gradient_kernel_matches_one_rounding_of_the_exact_product():
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


@pytest.mark.parametrize("value", ("1", "2"))
def test_off_cuda_every_mode_runs_todays_fp32_router(monkeypatch, value):
    monkeypatch.setenv("HALO_ROUTER_TC", value)
    assert router_tc_mode() == int(value)
    x = torch.randn(9, 24).to(torch.bfloat16).requires_grad_()
    w = torch.randn(6, 24).to(torch.bfloat16)
    got = router_logits(x, w)
    assert got.dtype == torch.float32
    assert torch.equal(got, router_logits_fp32(x, w))


def test_unknown_modes_are_off_and_unset_is_mode_2(monkeypatch):
    monkeypatch.setenv("HALO_ROUTER_TC", "7")
    assert router_tc_mode() == 0
    monkeypatch.setenv("HALO_ROUTER_TC", "0")
    assert router_tc_mode() == 0
    monkeypatch.delenv("HALO_ROUTER_TC")
    assert router_tc_mode() == 2
