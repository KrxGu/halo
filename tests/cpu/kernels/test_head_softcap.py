#!/usr/bin/env python
"""The fused head softcap (``halo/kernels/head_softcap.py``) under Triton's interpreter in a fresh process: the padded
head's logits and hidden-state gradient through it against the eager softcap over ``_PaddedHeadLinear``, its zeroed
padding, and its CUDA build's explicit-rounding PTX. Bit-equality with PyTorch's CUDA ops is checked on the GPU."""

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import head_softcap
from halo.models import padded_head
from halo.models.padded_head import softcapped_head_logits
from tests.common.repo import probe_findings

_MARKER = "HEAD_SOFTCAP_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.models import padded_head
from halo.models.padded_head import _PaddedHeadLinear, _PaddedSoftcapHeadLinear, _padded_weight
from halo.kernels.head_softcap import softcap_backward

padded_head._BACKWARD_CHUNK_ROWS = 5  # several chunks and a ragged last one
findings = []
columns, width, rows, cap = 70, 16, 23, 30.0
gen = torch.Generator().manual_seed(0)
head = torch.nn.Linear(width, columns, bias=False).to(torch.bfloat16).requires_grad_(False)
weight = _padded_weight(head)
base = (torch.randn(rows, width, generator=gen) * 4).to(torch.bfloat16)
targets = torch.randint(0, columns, (rows,), generator=gen)

def score(fn):
    hidden = base.clone().requires_grad_()
    logits = fn(hidden)
    F.cross_entropy(logits, targets, reduction="sum").backward()
    return logits.detach(), hidden.grad

eager = score(lambda h: torch.tanh(_PaddedHeadLinear.apply(h, weight, columns).float() / cap) * cap)
fused = score(lambda h: _PaddedSoftcapHeadLinear.apply(h, weight, columns, cap))
for name, a, b in zip(("logits", "grad"), eager, fused):
    if a.dtype != b.dtype or a.shape != b.shape:
        findings.append(f"{name} {b.dtype} {tuple(b.shape)} != {a.dtype} {tuple(a.shape)}")
    elif not torch.allclose(a.float(), b.float(), atol=1e-2, rtol=1e-2):
        findings.append(f"{name} off by {(a.float() - b.float()).abs().max().item()}")

plane = (torch.randn(rows, 128, generator=gen) * 50).to(torch.bfloat16)
grad = torch.randn(rows, columns, generator=gen)
out = torch.full((rows, 128), 7.0, dtype=torch.bfloat16)
softcap_backward(plane, grad, cap, out)
x = plane[:, :columns].float().requires_grad_()
(torch.tanh(x / cap) * cap).backward(grad)
if out[:, columns:].any():
    findings.append("padding columns not zeroed")
if not torch.allclose(out[:, :columns].float(), x.grad.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2):
    findings.append("plane gradient off")
print(MARKER + "|".join(findings))
"""


def test_the_fused_head_matches_the_eager_softcap_under_the_interpreter():
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


@pytest.mark.parametrize("arch", (90, 100, 103), ids=lambda arch: f"sm_{arch}")
@pytest.mark.parametrize("fma", (True, False), ids=("fma", "mul_sub"))
def test_the_cuda_build_rounds_every_step_explicitly(arch, fma):
    """Triton flushes subnormals and may contract, so each step PyTorch rounds is explicit ``mul.rn``/``fma.rn``."""
    asm = {}
    for kernel, out_type in ((head_softcap._fwd_kernel, "*fp32"), (head_softcap._bwd_kernel, "*bf16")):
        constexprs = {"BLOCK": head_softcap._BLOCK, "EXACT": True}
        constexprs |= {"FMA": fma} if "FMA" in kernel.arg_names else {}
        types = {"plane_ptr": "*bf16", "grad_ptr": "*fp32", "out_ptr": out_type, "inv_cap": "fp32", "cap": "fp32"}
        signature = {name: "constexpr" if name in constexprs else types.get(name, "i32") for name in kernel.arg_names}
        source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
        asm[kernel.__name__] = triton.compile(source, target=GPUTarget("cuda", arch, 32)).asm["ttgir"]
    assert "mul.rn.f32" in asm["_fwd_kernel"] and "fma.rn" not in asm["_fwd_kernel"]
    assert ("fma.rn.f32" in asm["_bwd_kernel"]) == fma and ("sub.rn.f32" in asm["_bwd_kernel"]) != fma


def test_the_reciprocal_is_taken_in_fp32():
    assert head_softcap._inverse(30.0) == float(torch.tensor(1.0) / torch.tensor(30.0))


class _Softcap(nn.Module):
    softcap = 30.0

    def forward(self, x):
        return torch.tanh(x / self.softcap) * self.softcap


@pytest.mark.parametrize(("flag", "pads", "fused"), [("1", True, True), ("0", True, False), ("1", False, False)])
def test_the_switch_routes_only_a_padded_head(monkeypatch, flag, pads, fused):
    monkeypatch.setenv("HALO_HEAD_FUSED_SOFTCAP", flag)
    monkeypatch.setattr(padded_head, "_pads", lambda head, hidden: pads)
    calls = []
    monkeypatch.setattr(padded_head._PaddedSoftcapHeadLinear, "apply", lambda *args: calls.append(args[2:]) or "fused")
    head = nn.Linear(4, 70, bias=False).requires_grad_(False)
    padded_head.install_padded_head(head)
    hidden = torch.randn(3, 4)
    out = softcapped_head_logits(head, hidden, _Softcap())
    assert (calls == [(70, 30.0)]) == fused
    if not fused:
        assert torch.equal(out, _Softcap()(head(hidden).float()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
