#!/usr/bin/env python
"""Inkling 2's block-attention readout is the batched matmul it replaces, in value and in both gradients."""

import pytest
import torch

from halo.models.families.inkling2 import _weighted_block_sum

TOKENS, HIDDEN = 64, 48


@pytest.mark.parametrize("blocks", [1, 2, 3, 5])
@pytest.mark.parametrize("queries", [1, 4])
def test_weighted_block_sum_matches_batched_matmul(blocks: int, queries: int, monkeypatch):
    monkeypatch.setenv("HALO_SPLIT_READOUT", "1")
    generator = torch.Generator().manual_seed(blocks * 10 + queries)
    weights = torch.randn(1, TOKENS, blocks, queries, generator=generator, dtype=torch.float64).softmax(dim=-2)
    states = torch.randn(1, TOKENS, blocks, HIDDEN, generator=generator, dtype=torch.float64)
    probe = torch.randn(1, TOKENS, queries, HIDDEN, generator=generator, dtype=torch.float64)
    results = []
    for readout in (lambda w, s: w.transpose(-1, -2) @ s, _weighted_block_sum):
        w, s = weights.clone().requires_grad_(), states.clone().requires_grad_()
        out = readout(w, s)
        (out * probe).sum().backward()
        results.append((out.detach(), w.grad, s.grad))
    for reference, candidate in zip(*results, strict=True):
        torch.testing.assert_close(candidate, reference, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
