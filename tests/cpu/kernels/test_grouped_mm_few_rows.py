#!/usr/bin/env python
"""The few-rows Triton grouped GEMM (``HALO_GROUPED_MM_FEW_ROWS``) under the Triton interpreter against
``F.grouped_mm`` on CPU, at both shipped tile configs and a tiny one: ragged and empty groups, K and N off the tile,
and the backward's transposed weight. The interpreter's ``tl.dot`` multiplies bf16 bit patterns as integers, so the
operands are bf16 values held in fp32: this pins the tiling, masking and group walk; bf16 MMA numerics need a GPU. In
a fresh process, since ``TRITON_INTERPRET`` is read at kernel definition."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "GROUPED_MM_FEW_ROWS_MISMATCHES:"

_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.grouped_mm_few_rows import MEDIUM_CONFIG, SMALL_CONFIG, TileConfig, grouped_mm_few_rows

findings = []
torch.manual_seed(0)
configs = {{"small": SMALL_CONFIG, "medium": MEDIUM_CONFIG, "tiny": TileConfig(16, 16, 16, 1, 1, 3)}}
# Ragged, an interior and a trailing empty group, one group past a 64-row tile, one row.
counts = (5, 0, 70, 1, 17, 0)
offs = torch.cumsum(torch.tensor(counts), 0).to(torch.int32)
for k, n in ((40, 24), (160, 136)):
    a = torch.randn(sum(counts), k, dtype=torch.bfloat16).float()
    w = (torch.randn(len(counts), k, n, dtype=torch.bfloat16) * 0.1).float()
    w_t = (torch.randn(len(counts), n, k, dtype=torch.bfloat16) * 0.1).float().transpose(1, 2)
    for weight_name, weight in (("contiguous", w), ("transposed", w_t)):
        off = F.grouped_mm(a, weight, offs=offs)
        exact = torch.cat([a[s:e].double() @ weight[g].double() for g, (s, e) in
                           enumerate(zip([0, *offs.tolist()[:-1]], offs.tolist()))])
        for name, cfg in configs.items():
            on = grouped_mm_few_rows(a, weight, offs, cfg)
            tag = f"{{name}}/{{weight_name}}/k{{k}}n{{n}}"
            if on.shape != off.shape or on.dtype != off.dtype:
                findings.append(f"{{tag}}: {{on.shape}} {{on.dtype}} vs {{off.shape}} {{off.dtype}}")
                continue
            # An fp32 accumulation of exact bf16 products: K roundings at most, each 2**-24 of the running magnitude.
            magnitude = torch.cat([a[s:e].abs().double() @ weight[g].abs().double() for g, (s, e) in
                                   enumerate(zip([0, *offs.tolist()[:-1]], offs.tolist()))])
            bound = magnitude * k * 2.0**-24 + 1e-30
            if not bool(((on.double() - exact).abs() <= bound).all()):
                findings.append(f"{{tag}}: not an fp32 sum, max err {{(on.double() - exact).abs().max().item()}}")
            if not bool(((on.double() - off.double()).abs() <= 2 * bound).all()):
                findings.append(f"{{tag}}: differs from F.grouped_mm past fp32 accumulation error")
            if not torch.equal(on, off):
                print("NOT_BIT_EQUAL", tag, int((on != off).sum()), "of", on.numel())
print({_MARKER!r} + "|".join(findings))
"""


def test_few_rows_kernel_matches_grouped_mm_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
