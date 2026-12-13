#!/usr/bin/env python
"""A frozen head on a padded width scores the same logits, loss and hidden-state gradient as the plain linear, holds its
weight once, and leaves any head it cannot serve on the ordinary linear."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.models import padded_head
from halo.models.padded_head import _padded_weight, _PaddedHeadLinear, install_padded_head, padded_width

_COLUMNS, _WIDTH, _ROWS = 70, 16, 23


def _head(dtype=torch.float32) -> nn.Linear:
    torch.manual_seed(0)
    head = nn.Linear(_WIDTH, _COLUMNS, bias=False).to(dtype)
    head.weight.requires_grad_(False)
    return head


def _softcapped_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy((torch.tanh(logits.float() / 30.0) * 30.0), targets, reduction="sum")


def test_padded_width_rounds_up_to_64():
    assert [padded_width(n) for n in (64, 65, 200058, 201024)] == [64, 128, 200064, 201024]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loss_logits_and_hidden_gradient_match_the_plain_linear(dtype, monkeypatch):
    monkeypatch.setattr(padded_head, "_BACKWARD_CHUNK_ROWS", 5)  # several chunks and a ragged last one
    head = _head(dtype)
    targets = torch.randint(0, _COLUMNS, (_ROWS,), generator=torch.Generator().manual_seed(1))
    base = torch.randn(_ROWS, _WIDTH, generator=torch.Generator().manual_seed(2)).to(dtype)

    plain = base.clone().requires_grad_()
    plain_logits = head(plain)
    _softcapped_loss(plain_logits, targets).backward()

    padded = base.clone().requires_grad_()
    padded_logits = _PaddedHeadLinear.apply(padded, _padded_weight(head), _COLUMNS)
    _softcapped_loss(padded_logits, targets).backward()

    assert padded_logits.shape == plain_logits.shape
    tolerance = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    assert torch.allclose(padded_logits.float(), plain_logits.float(), **tolerance)
    assert torch.allclose(padded.grad.float(), plain.grad.float(), **tolerance)


def test_a_three_dimensional_hidden_keeps_its_leading_shape():
    head = _head()
    hidden = torch.randn(2, 5, _WIDTH, requires_grad=True)
    logits = _PaddedHeadLinear.apply(hidden, _padded_weight(head), _COLUMNS)
    assert logits.shape == (2, 5, _COLUMNS)
    logits.sum().backward()
    assert hidden.grad.shape == hidden.shape
    assert torch.allclose(hidden.grad, head.weight.sum(0).expand_as(hidden))


def test_the_weight_is_held_once_as_a_view_of_zero_padded_storage():
    head = _head()
    before = head.weight.detach().clone()
    padded = _padded_weight(head)
    assert padded.shape == (padded_width(_COLUMNS), _WIDTH)
    assert head.weight.shape == (_COLUMNS, _WIDTH) and torch.equal(head.weight, before)
    assert head.weight.untyped_storage().data_ptr() == padded.untyped_storage().data_ptr()
    assert head.weight.data_ptr() == padded.data_ptr()
    assert not padded[_COLUMNS:].any()
    assert _padded_weight(head).data_ptr() == padded.data_ptr()  # a second use does not copy again


def test_a_replaced_parameter_is_padded_again():
    head = _head()
    _padded_weight(head)
    head.weight.data = torch.randn(_COLUMNS, _WIDTH)  # a cast or a load swapped the storage
    padded = _padded_weight(head)
    assert torch.equal(padded[:_COLUMNS], head.weight) and not padded[_COLUMNS:].any()


def test_install_leaves_a_head_the_path_cannot_serve_on_the_plain_linear():
    head = _head()
    install_padded_head(head)
    hidden = torch.randn(3, _WIDTH)
    assert torch.equal(head(hidden), F.linear(hidden, head.weight))  # CPU: the ordinary linear
    assert head.weight.untyped_storage().nbytes() == _COLUMNS * _WIDTH * 4  # and no padded copy was made
    trained = nn.Linear(_WIDTH, _COLUMNS, bias=False)
    install_padded_head(trained)
    install_padded_head(trained)
    assert trained(hidden).requires_grad


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
