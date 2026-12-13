#!/usr/bin/env python
"""Inkling-2-Mini's training forward scores the same loss, token accuracy and trainable gradients with
``HALO_GRADED_HEAD`` and ``HALO_HEAD_CHUNK_ROWS`` as with upstream's head, and refuses the combinations it cannot serve."""

from __future__ import annotations

import pytest
import torch

import halo.model_loading.inkling2_head_loss as inkling2_head_loss
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.inkling2_head_loss import DEFAULT_HEAD_CHUNK_ROWS, apply_inkling2_fused_head_loss
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

_BATCH, _SEQ = 2, 24
# The upstream head: the graded and the chunked head are on by default.
_UPSTREAM = {"HALO_GRADED_HEAD": "0", "HALO_HEAD_CHUNK_ROWS": "0"}


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    apply_inkling2_fused_head_loss()


def _batch():
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (_BATCH, _SEQ), generator=generator)
    labels = ids.clone()
    labels[torch.rand(ids.shape, generator=generator) < 0.3] = LABEL_IGNORE_INDEX
    labels[:, 0] = LABEL_IGNORE_INDEX
    return ids, labels


def _run(monkeypatch, env: dict[str, str], *, freeze_head: bool = True):
    for name in ("HALO_GRADED_HEAD", "HALO_HEAD_CHUNK_ROWS", "HALO_FUSED_HEAD_LOSS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    excite_messages(model)
    model.train()
    model.lm_head.weight.requires_grad_(not freeze_head)
    ids, labels = _batch()
    output = model(input_ids=ids, labels=labels)
    output.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return output, grads


@pytest.mark.parametrize(
    "env",
    [
        {"HALO_GRADED_HEAD": "1"},
        {"HALO_GRADED_HEAD": "0", "HALO_HEAD_CHUNK_ROWS": "7"},
        {"HALO_GRADED_HEAD": "1", "HALO_HEAD_CHUNK_ROWS": "7"},
        {},
    ],
)
def test_loss_accuracy_and_gradients_match_upstreams_head(monkeypatch, env):
    plain, plain_grads = _run(monkeypatch, _UPSTREAM)
    got, grads = _run(monkeypatch, env)
    assert plain.logits is not None and got.logits is None
    torch.testing.assert_close(got.loss, plain.loss, rtol=1e-5, atol=1e-6)
    shifted = torch.nn.functional.pad(_batch()[1], (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    supervised = shifted != LABEL_IGNORE_INDEX
    want_accuracy = ((plain.logits.argmax(-1) == shifted) & supervised).sum() / supervised.sum()
    torch.testing.assert_close(got.token_accuracy, want_accuracy)
    assert grads.keys() == plain_grads.keys() and grads
    for name, grad in grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-6, msg=lambda m, n=name: f"{n}: {m}")


def test_a_trainable_head_refuses_the_chunked_loss(monkeypatch):
    with pytest.raises(ValueError, match="frozen output head"):
        _run(monkeypatch, {"HALO_HEAD_CHUNK_ROWS": "7"}, freeze_head=False)


def test_the_graded_head_is_on_by_default_and_turns_off(monkeypatch):
    assert _run(monkeypatch, {})[0].logits is None
    for off in ("0", "off"):
        assert _run(monkeypatch, {"HALO_GRADED_HEAD": off, "HALO_HEAD_CHUNK_ROWS": "0"})[0].logits is not None


def test_the_chunked_head_is_on_by_default_for_a_frozen_head_and_turns_off(monkeypatch):
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["chunk_rows"])
        return real(*args, **kwargs)

    real = inkling2_head_loss.head_loss
    monkeypatch.setattr(inkling2_head_loss, "head_loss", spy)
    assert DEFAULT_HEAD_CHUNK_ROWS == 2048
    _run(monkeypatch, {})
    _run(monkeypatch, {}, freeze_head=False)  # a trainable head takes no chunks unless asked, and is not refused
    for off in ("0", " 0 "):
        _run(monkeypatch, {"HALO_HEAD_CHUNK_ROWS": off})
    assert seen == [2048, 0, 0, 0]


def test_the_graded_loss_trains_a_trainable_head(monkeypatch):
    _, plain_grads = _run(monkeypatch, _UPSTREAM, freeze_head=False)
    _, grads = _run(monkeypatch, {"HALO_GRADED_HEAD": "1"}, freeze_head=False)
    torch.testing.assert_close(grads["lm_head.weight"], plain_grads["lm_head.weight"], rtol=1e-4, atol=1e-6)


def test_the_liger_loss_and_the_new_switches_are_exclusive(monkeypatch):
    with pytest.raises(ValueError, match="HALO_FUSED_HEAD_LOSS replaces"):
        _run(monkeypatch, {"HALO_FUSED_HEAD_LOSS": "1", "HALO_GRADED_HEAD": "1"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
