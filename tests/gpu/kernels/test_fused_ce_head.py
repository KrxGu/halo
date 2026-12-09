#!/usr/bin/env python
"""The fused softcap cross-entropy head (``HALO_FUSED_CE_HEAD``) against the planes it replaces, bit for bit: the row
statistics against aten's ``log_softmax`` over the softcap kernel's logits, and a scored chunk (loss, hidden-state
gradient, argmax) with the switch on and off, at the vocabulary's real width with ignored rows and ragged row counts."""

import os

import torch
import torch.nn.functional as F

from halo.kernels.fused_ce_head import row_statistics
from halo.kernels.head_softcap import softcap_forward
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.padded_head import _fused_chunk_loss, padded_width
from tests.common.harness import gpu_test_main, record_check

KNOB = "HALO_FUSED_CE_HEAD"
CAP = 30.0
SHAPES = ((200058, 129), (200058, 2048), (50003, 37), (9000, 6), (8192, 5))


def _plane(rows: int, columns: int, scale: float) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + columns)
    plane = torch.randn(rows, padded_width(columns), generator=gen, device="cuda") * scale
    return plane.to(torch.bfloat16)


def _targets(rows: int, columns: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(columns)
    targets = torch.randint(0, columns, (rows,), generator=gen, device="cuda")
    return torch.where(torch.arange(rows, device="cuda") % 5 == 3, LABEL_IGNORE_INDEX, targets)


def test_row_statistics_match_log_softmax(columns: int, rows: int, scale: float) -> None:
    plane, targets = _plane(rows, columns, scale), _targets(rows, columns)
    logits, predicted = softcap_forward(plane, columns, CAP, argmax=True)
    logp = torch.log_softmax(logits, dim=-1)
    top, log_sum, index, logp_target = row_statistics(plane, targets, columns, CAP, LABEL_IGNORE_INDEX)
    graded = targets != LABEL_IGNORE_INDEX
    expected = logp.gather(1, targets.clamp_min(0).unsqueeze(1)).squeeze(1)
    assert torch.equal(index[graded], predicted[graded]), "argmax"
    assert torch.equal(top[graded], logits.max(dim=-1).values[graded]), "max"
    assert torch.equal(logp_target[graded], expected[graded]), (
        f"logp at target: {(logp_target - expected)[graded].abs().max().item():.3e}, "
        f"{(logp_target != expected)[graded].sum().item()} of {int(graded.sum())} rows differ"
    )
    assert not logp_target[~graded].any()


def test_chunk_matches_planes(columns: int, rows: int, scale: float) -> None:
    gen = torch.Generator(device="cuda").manual_seed(columns + rows)
    width = 256
    weight = torch.zeros(padded_width(columns), width, dtype=torch.bfloat16, device="cuda")
    weight[:columns] = (torch.randn(columns, width, generator=gen, device="cuda") * 0.3).to(torch.bfloat16)
    hidden = (torch.randn(rows, width, generator=gen, device="cuda") * scale).to(torch.bfloat16)
    targets = _targets(rows, columns)
    denominator = torch.tensor(float(rows), device="cuda")
    os.environ.pop(KNOB, None)
    want = _fused_chunk_loss(hidden, weight, columns, CAP, targets, denominator)
    os.environ[KNOB] = "1"
    try:
        got = _fused_chunk_loss(hidden, weight, columns, CAP, targets, denominator)
    finally:
        os.environ.pop(KNOB)
    graded = targets != LABEL_IGNORE_INDEX
    # An ignored row's argmax is never read (the correct count masks it), so the fused path leaves it 0.
    want = (*want[:2], want[2][graded])
    got = (*got[:2], got[2][graded])
    for name, a, b in zip(("loss", "grad", "argmax"), want, got, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b), (
            f"{name} differs: {(a.float() - b.float()).abs().max().item():.3e}"
        )


def test_all_ignored_chunk_has_zero_gradient() -> None:
    columns, rows = 9000, 8
    plane = _plane(rows, columns, 3.0)
    targets = torch.full((rows,), LABEL_IGNORE_INDEX, device="cuda")
    _, log_sum, _, logp_target = row_statistics(plane, targets, columns, CAP, LABEL_IGNORE_INDEX)
    assert not log_sum.any() and not logp_target.any()


@gpu_test_main(exact_world_size=1, prefix="fused_ce_head", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for columns, rows in SHAPES:
        for scale in (1.0, 12.0):
            tag = f"{columns}x{rows}@{scale}"
            record_check(checks, f"stats[{tag}]", lambda: test_row_statistics_match_log_softmax(columns, rows, scale))
            record_check(checks, f"chunk[{tag}]", lambda: test_chunk_matches_planes(columns, rows, scale))
    record_check(checks, "all_ignored", test_all_ignored_chunk_has_zero_gradient)
    return {"checks": checks}


if __name__ == "__main__":
    run()
