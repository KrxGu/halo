#!/usr/bin/env python
"""The fused softcap cross-entropy head (``halo/kernels/fused_ce_head.py``) under Triton's interpreter in a fresh
process: row statistics and the chunk's loss, hidden-state gradient and argmax against the planes it replaces, with
ignored rows, odd row counts (both alignments of aten's softmax) and a ragged width. Bit-equality is checked on the GPU."""

from tests.common.repo import probe_findings

_MARKER = "FUSED_CE_HEAD_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.fused_ce_head import row_statistics
from halo.kernels.head_softcap import softcap_forward
from halo.models.padded_head import _fused_chunk_loss, padded_width

findings = []
columns, width, rows, cap = 9001, 16, 7, 30.0
gen = torch.Generator().manual_seed(0)
weight = torch.zeros(padded_width(columns), width, dtype=torch.bfloat16)
weight[:columns] = torch.randn(columns, width, generator=gen).to(torch.bfloat16)
hidden = (torch.randn(rows, width, generator=gen) * 3).to(torch.bfloat16)
targets = torch.randint(0, columns, (rows,), generator=gen)
targets[2] = -100
graded = targets != -100

plane = hidden @ weight.t()
logits, predicted = softcap_forward(plane, columns, cap, argmax=True)
logp = torch.log_softmax(logits, dim=-1)
top, log_sum, index, logp_target = row_statistics(plane, targets, columns, cap, -100)
if not torch.equal(top[graded], logits.max(-1).values[graded]):
    findings.append("row max")
if not torch.equal(index[graded], predicted[graded]):
    findings.append("argmax")
want = logp.gather(1, targets.clamp_min(0)[:, None])[:, 0]
if not torch.allclose(logp_target[graded], want[graded], atol=1e-5, rtol=1e-5):
    findings.append(f"logp at target off by {(logp_target - want)[graded].abs().max().item()}")
if logp_target[~graded].any() or log_sum[~graded].any():
    findings.append("ignored row has statistics")

# Gradient and loss against autograd through the eager softcap.
x = plane[:, :columns].float().requires_grad_()
eager = torch.tanh(x / cap) * cap
denominator = torch.tensor(5.0)
loss = F.cross_entropy(eager, targets, ignore_index=-100, reduction="sum") / denominator
loss.backward()
os.environ["HALO_FUSED_CE_HEAD"] = "1"
got_loss, got_grad, got_predicted = _fused_chunk_loss(hidden, weight, columns, cap, targets, denominator)
if not torch.allclose(got_loss, loss.detach(), atol=1e-5, rtol=1e-5):
    findings.append(f"loss {got_loss} != {loss}")
want_grad = (x.grad.to(torch.bfloat16).float() @ weight[:columns].float())
if not torch.allclose(got_grad.float(), want_grad, atol=0.2, rtol=0.05):
    findings.append("hidden gradient off")
if got_grad[~graded].any():
    findings.append("ignored row got a gradient")
print(MARKER + "|".join(findings))
"""


def test_the_fused_ce_head_matches_the_planes_under_the_interpreter():
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []
