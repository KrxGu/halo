#!/usr/bin/env python
"""Scoring only the supervised rows, and scoring in chunks, give the loss, the hidden-state gradient and the correct
count of the full head, and each leaves out the planes it exists to drop."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.graded_head import head_loss

_ROWS, _WIDTH, _VOCAB, _SOFTCAP = 37, 16, 70, 30.0


def _project_with(head: nn.Linear):
    return lambda rows: torch.tanh(head(rows).float() / _SOFTCAP) * _SOFTCAP


def _case(dtype=torch.float32, labelled=0.75):
    generator = torch.Generator().manual_seed(0)
    head = nn.Linear(_WIDTH, _VOCAB, bias=False).to(dtype)
    head.weight.requires_grad_(False)
    hidden = torch.randn(_ROWS, _WIDTH, generator=generator).to(dtype)
    targets = torch.randint(0, _VOCAB, (_ROWS,), generator=generator)
    targets[torch.rand(_ROWS, generator=generator) > labelled] = LABEL_IGNORE_INDEX
    return head, hidden, targets


def _plain(head, hidden, targets, denominator):
    hidden = hidden.clone().requires_grad_()
    logits = _project_with(head)(hidden)
    loss = F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / denominator
    loss.backward()
    correct = ((logits.argmax(-1) == targets) & (targets != LABEL_IGNORE_INDEX)).sum().float()
    return loss.detach(), hidden.grad, correct


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(("graded_only", "chunk_rows"), [(True, 0), (False, 8), (True, 8), (False, 1000), (True, 5)])
def test_loss_gradient_and_accuracy_match_the_full_head(dtype, graded_only, chunk_rows):
    head, hidden, targets = _case(dtype)
    denominator = (targets != LABEL_IGNORE_INDEX).sum().float()
    want_loss, want_grad, want_correct = _plain(head, hidden, targets, denominator)

    got = hidden.clone().requires_grad_()
    loss, correct = head_loss(
        _project_with(head), got, targets, denominator, graded_only=graded_only, chunk_rows=chunk_rows
    )
    (loss * 2).backward()  # the incoming gradient is not 1: the chunks must scale theirs

    tolerance = {"atol": 1e-6, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    torch.testing.assert_close(loss, want_loss, **tolerance)
    torch.testing.assert_close(got.grad.float(), 2 * want_grad.float(), **tolerance)
    assert correct == want_correct


def test_unsupervised_rows_get_exactly_zero_gradient():
    head, hidden, targets = _case()
    got = hidden.clone().requires_grad_()
    loss, _ = head_loss(_project_with(head), got, targets, 7.0, graded_only=True, chunk_rows=4)
    loss.backward()
    unsupervised = targets == LABEL_IGNORE_INDEX
    assert unsupervised.any() and (got.grad[unsupervised] == 0).all() and (got.grad[~unsupervised] != 0).any()


def test_graded_rows_alone_reach_the_head():
    head, hidden, targets = _case()
    seen = []

    def project(rows):
        seen.append(rows.shape[0])
        return _project_with(head)(rows)

    head_loss(project, hidden.clone().requires_grad_(), targets, 1.0, graded_only=True, chunk_rows=0)
    assert seen == [int((targets != LABEL_IGNORE_INDEX).sum())]


def test_chunks_never_hold_more_rows_than_asked_and_keep_no_plane():
    head, hidden, targets = _case()
    seen = []

    def project(rows):
        seen.append(rows.shape[0])
        return _project_with(head)(rows)

    got = hidden.clone().requires_grad_()
    loss, _ = head_loss(project, got, targets, 1.0, graded_only=False, chunk_rows=8)
    assert max(seen) == 8 and sum(seen) == _ROWS
    # The planes die with their chunk: what the loss keeps for backward is the [rows, hidden] gradient alone.
    assert [tuple(t.shape) for t in loss.grad_fn.saved_tensors] == [(_ROWS, _WIDTH)]


def test_a_batch_with_no_supervised_row_has_zero_loss_and_gradient():
    head, hidden, _ = _case()
    targets = torch.full((_ROWS,), LABEL_IGNORE_INDEX)
    for chunk_rows in (0, 8):
        got = hidden.clone().requires_grad_()
        loss, correct = head_loss(_project_with(head), got, targets, 1.0, graded_only=True, chunk_rows=chunk_rows)
        loss.backward()
        assert loss == 0 and correct == 0 and (got.grad == 0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
