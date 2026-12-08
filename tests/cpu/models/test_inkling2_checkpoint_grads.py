#!/usr/bin/env python
"""Bit-equality of ``HALO_CKPT_AUTOGRAD_GRAD`` under reentrant checkpointing, on against off: the checkpoint takes its
inputs' gradients from their ``AccumulateGrad`` pre-hooks, so a strided gradient is not copied into ``.grad``."""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

from halo.models import gradient_checkpointing as gc_module
from halo.models.gradient_checkpointing import scoped_checkpoint_func

_SWITCHES = ("HALO_CKPT_AUTOGRAD_GRAD",)


class _Toy(nn.Module):
    """Takes ``x`` ``[4, 6]`` and hands it a gradient that is a strided slice of a larger one."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(12, 6))

    def forward(self, x, y):
        return torch.cat([x, y], dim=-1) @ self.weight


def _toy_run(monkeypatch, enabled: bool):
    monkeypatch.setenv("HALO_CKPT_AUTOGRAD_GRAD", "1" if enabled else "0")
    torch.manual_seed(0)
    module = _Toy()
    seen = []
    module.weight.register_post_accumulate_grad_hook(lambda param: seen.append(param.grad.clone()))
    checkpoint = scoped_checkpoint_func(functools.partial(torch_checkpoint.checkpoint, use_reentrant=True))
    x, y = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6, requires_grad=True)
    out = checkpoint(module, x * 1.0, y * 1.0)
    out.square().sum().backward()
    return x.grad, y.grad, module.weight.grad, seen


def test_the_captured_checkpoint_gradients_are_bit_equal(monkeypatch):
    calls = []
    original = gc_module._take_gradient
    monkeypatch.setattr(gc_module, "_take_gradient", lambda *args: calls.append(1) or original(*args))
    want = _toy_run(monkeypatch, False)
    assert not calls
    got = _toy_run(monkeypatch, True)
    assert len(calls) == 2
    for a, b in zip(got[:3], want[:3], strict=True):
        assert torch.equal(a, b)
    # The parameter keeps its own AccumulateGrad and its hooks.
    assert len(got[3]) == len(want[3]) == 1 and torch.equal(got[3][0], want[3][0])


def test_a_non_reentrant_checkpoint_is_left_alone(monkeypatch):
    monkeypatch.setenv("HALO_CKPT_AUTOGRAD_GRAD", "1")
    calls = []
    monkeypatch.setattr(gc_module, "_take_gradient", lambda *args: calls.append(1) or (None,))
    checkpoint = scoped_checkpoint_func(functools.partial(torch_checkpoint.checkpoint, use_reentrant=False))
    x = torch.randn(4, 6, requires_grad=True)
    checkpoint(lambda t: t.square(), x * 1.0).sum().backward()
    assert not calls and x.grad is not None


def test_the_switches_are_off_by_default(monkeypatch):
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising=False)
    assert not gc_module.uses_checkpoint_grad_capture()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
