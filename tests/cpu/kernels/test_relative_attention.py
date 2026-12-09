#!/usr/bin/env python
"""Inkling 2's Triton attention kernels under Triton's interpreter, against the dense computation: outputs and gradients
with a sliding window, packed documents, left padding, grouped KV heads and a relative extent shorter than the row; and
a looped model with LoRA, reentrant checkpointing and a packed row trained as on eager, every fused kernel on."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "RELATIVE_ATTENTION_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.relative_attention_reference import {{check}}
print({_MARKER!r} + "|".join({{check}}()))
"""


@pytest.mark.parametrize(
    "check",
    [
        "interpreted_attention_findings",
        "interpreted_fwd_v2_findings",
        "interpreted_split_findings",
        "interpreted_skewed_logits_findings",
        "interpreted_unfilled_findings",
        "interpreted_small_tile_findings",
        "interpreted_dq_from_ds_findings",
        "interpreted_model_findings",
    ],
)
def test_the_kernels_match_eager_attention(check):
    assert probe_findings(_PROBE.format(check=check), _MARKER) == []


def test_a_kept_logits_table_is_never_read_for_another_tensor_at_a_freed_address():
    """The table kept per ``proj`` is keyed by its address and version: a ``proj`` freed and another of the same shape
    made (version 0 again, often the same address) must get its own table, not the first one's."""
    import torch  # noqa: PLC0415

    from halo.kernels import relative_attention as ra  # noqa: PLC0415

    for seed in range(20):
        proj = torch.randn(16, 100, generator=torch.Generator().manual_seed(seed))
        table = ra._logits_table(proj, 100, 128, torch.float32)
        assert torch.equal(table, ra._build_logits_table(proj, 100, 128, torch.float32)), seed
        del proj


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
