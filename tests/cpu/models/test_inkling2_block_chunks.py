#!/usr/bin/env python
"""With ``HALO_BLOCK_CHUNKS`` a checkpointed Inkling-2-Mini layer keeps the tensors its block states stack from instead of
a stacked copy: the loss and every gradient are the plain path's, in every checkpointing and unchecked mix, and the
checkpoints hold fewer bytes."""

from __future__ import annotations

import pytest
import torch

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_block_chunks import apply_inkling2_block_chunks, block_chunks_enabled, tracker
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_SEQ = 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    apply_inkling2_block_chunks()


def _run(monkeypatch, enabled: bool, *, reentrant: bool, unchecked: tuple[int, ...] = ()):
    monkeypatch.setenv("HALO_BLOCK_CHUNKS", "1" if enabled else "0")
    tracker.verified = False
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    held: dict[int, int] = {}
    for index, layer in enumerate(model.model.layers):
        layer.gradient_checkpointing = index not in unchecked
        inner = layer._gradient_checkpointing_func

        def record(function, *args, _inner=inner, **kwargs):
            for tensor in args:
                if isinstance(tensor, torch.Tensor):
                    held[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
            return _inner(function, *args, **kwargs)

        layer._gradient_checkpointing_func = record
    ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (2, _SEQ), generator=torch.Generator().manual_seed(1)
    )
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, sum(held.values())


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("unchecked", [(), (1, 3), (0, 2, 4, 5)])
def test_loss_and_gradients_match_the_stacked_path(monkeypatch, reentrant, unchecked):
    want_loss, want_grads, _ = _run(monkeypatch, False, reentrant=reentrant, unchecked=unchecked)
    loss, grads, _ = _run(monkeypatch, True, reentrant=reentrant, unchecked=unchecked)
    torch.testing.assert_close(loss, want_loss, rtol=0, atol=0)
    assert grads.keys() == want_grads.keys() and grads
    # Summing the same terms in another order moves fp32 results by a few 1e-7 of the tensor's size, so the check is
    # relative to each tensor's norm; a missing or misrouted gradient is off by order 1.
    for name, grad in grads.items():
        error = (grad - want_grads[name]).norm() / want_grads[name].norm().clamp_min(1e-30)
        assert error < 5e-6, f"{name}: relative error {error:.3e}"


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoints_hold_fewer_bytes(monkeypatch, reentrant):
    _, _, stacked = _run(monkeypatch, False, reentrant=reentrant)
    _, _, chunked = _run(monkeypatch, True, reentrant=reentrant)
    assert chunked < 0.8 * stacked


def test_the_switch_is_on_by_default_and_turns_off(monkeypatch):
    monkeypatch.delenv("HALO_BLOCK_CHUNKS", raising=False)
    assert block_chunks_enabled()
    for off in ("0", "off"):
        monkeypatch.setenv("HALO_BLOCK_CHUNKS", off)
        assert not block_chunks_enabled()


def test_the_tracker_is_empty_after_a_forward(monkeypatch):
    _run(monkeypatch, True, reentrant=True)
    assert tracker.last_block is None and tracker.current == () and tracker.verified


def test_a_wrong_tracking_is_refused(monkeypatch):
    monkeypatch.setattr(tracker, "observe", lambda layer, hidden, block_states: (hidden.unsqueeze(-2) * 0 + 1,))
    with pytest.raises(RuntimeError, match="HALO_BLOCK_CHUNKS tracked"):
        _run(monkeypatch, True, reentrant=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
