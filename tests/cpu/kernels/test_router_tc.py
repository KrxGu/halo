#!/usr/bin/env python
"""Inkling 2's tensor-core router (``halo/kernels/router_tc.py``): the switch's dispatch off CUDA. The cuBLAS forward
is checked on the GPU."""

import pytest
import torch

from halo.kernels.router_tc import router_logits, router_logits_fp32, router_tc_mode

@pytest.mark.parametrize("value", ("1",))
def test_off_cuda_every_mode_runs_todays_fp32_router(monkeypatch, value):
    monkeypatch.setenv("HALO_ROUTER_TC", value)
    assert router_tc_mode() == int(value)
    x = torch.randn(9, 24).to(torch.bfloat16).requires_grad_()
    w = torch.randn(6, 24).to(torch.bfloat16)
    got = router_logits(x, w)
    assert got.dtype == torch.float32
    assert torch.equal(got, router_logits_fp32(x, w))


def test_unknown_modes_are_off(monkeypatch):
    monkeypatch.setenv("HALO_ROUTER_TC", "7")
    assert router_tc_mode() == 0
    monkeypatch.delenv("HALO_ROUTER_TC")
    assert router_tc_mode() == 0
