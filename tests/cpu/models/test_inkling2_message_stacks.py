#!/usr/bin/env python
"""With ``HALO_INKLING2_STACKS_IN_CKPT`` Inkling-2-Mini's looped layers run their message read inside their checkpoint:
the loss and every gradient are bit-equal to the plain path's in every checkpointing, unchecked and block-chunk mix,
and no checkpoint keeps an fp32 message stack any more."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest
import torch

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_block_chunks import apply_inkling2_block_chunks, tracker
from halo.models.families.inkling2_message_stacks import SWITCH, apply_inkling2_message_stacks
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_SEQ = 24
_BATCH = 2
_HIDDEN = TINY_INKLING2_LOOP_TEXT["hidden_size"]
# Calls a later pass makes with messages: two later passes over the four looped layers.
_MESSAGE_CALLS = (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1) * (
    TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
)


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    apply_inkling2_block_chunks()
    apply_inkling2_message_stacks()


def _held_stacks(tensors, messages) -> list[torch.Tensor]:
    """The tensors among ``tensors`` that share storage with a message stack the forward read."""
    pointers = {message.untyped_storage().data_ptr() for message in messages}
    return [t for t in tensors if t.untyped_storage().data_ptr() in pointers]


def _run(
    monkeypatch,
    enabled: bool,
    *,
    reentrant: bool,
    unchecked: tuple[int, ...] = (),
    chunks: bool = False,
    trainable_queries: bool = False,
):
    monkeypatch.setenv(SWITCH, "1" if enabled else "0")
    monkeypatch.setenv("HALO_BLOCK_CHUNKS", "1" if chunks else "0")
    tracker.verified = False
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    # As under LoRA: the message queries are frozen.
    model.model.message_input.query.requires_grad_(trainable_queries)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    checkpoint_inputs: list[torch.Tensor] = []
    for index, layer in enumerate(model.model.layers):
        layer.gradient_checkpointing = index not in unchecked
        inner = layer._gradient_checkpointing_func

        def record(function, *args, _inner=inner, **kwargs):
            checkpoint_inputs.extend(arg for arg in args if isinstance(arg, torch.Tensor))
            return _inner(function, *args, **kwargs)

        layer._gradient_checkpointing_func = record
    saved: list[torch.Tensor] = []
    # Every message stack the forward reads, kept alive so no later tensor reuses its storage.
    messages: list[torch.Tensor] = []
    hook = model.model.message_input.register_forward_hook(lambda module, args, output: messages.append(output))

    def pack(tensor):
        saved.append(tensor)
        return tensor

    ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (_BATCH, _SEQ), generator=torch.Generator().manual_seed(1)
    )
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = model(input_ids=ids, labels=ids).loss
    hook.remove()
    assert len(messages) == _MESSAGE_CALLS
    assert all(tuple(m.shape) == (_BATCH, _SEQ, 4, _HIDDEN) and m.dtype == torch.float32 for m in messages)
    held = _held_stacks(checkpoint_inputs, messages), _held_stacks(saved, messages)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, *held, saved


def _assert_bit_equal(got, want) -> None:
    loss, grads = got
    want_loss, want_grads = want
    assert torch.equal(loss, want_loss)
    assert grads.keys() == want_grads.keys() and grads
    for name, grad in grads.items():
        assert torch.equal(grad, want_grads[name]), f"{name}: max diff {(grad - want_grads[name]).abs().max():.3e}"


@pytest.mark.parametrize("chunks", [False, True])
@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("unchecked", [(), (2, 5), (0, 2, 3, 4, 5)])
def test_loss_and_gradients_are_bit_equal(monkeypatch, reentrant, unchecked, chunks):
    want = _run(monkeypatch, False, reentrant=reentrant, unchecked=unchecked, chunks=chunks)[:2]
    got = _run(monkeypatch, True, reentrant=reentrant, unchecked=unchecked, chunks=chunks)[:2]
    _assert_bit_equal(got, want)
    # The messages reach the loss: the message gates of every looped layer hold a gradient.
    assert sum("_message_gate." in name for name in got[1]) > 0


@pytest.mark.parametrize("reentrant", [True, False])
def test_no_checkpoint_keeps_a_message_stack(monkeypatch, reentrant):
    _, _, plain_inputs, _, _ = _run(monkeypatch, False, reentrant=reentrant)
    _, _, inputs, _, _ = _run(monkeypatch, True, reentrant=reentrant)
    assert len(plain_inputs) == _MESSAGE_CALLS
    assert inputs == []


def test_the_forward_saves_no_message_stack_for_backward(monkeypatch):
    # A reentrant checkpoint saves its inputs through the saved-tensor hooks, as any op outside a checkpoint does.
    _, _, _, plain_held, plain_saved = _run(monkeypatch, False, reentrant=True)
    _, _, _, held, saved = _run(monkeypatch, True, reentrant=True)
    stack_bytes = _BATCH * _SEQ * 4 * _HIDDEN * 4
    assert sum(t.nbytes for t in plain_held) == _MESSAGE_CALLS * stack_bytes
    assert held == []
    # What the checkpoints take instead are tensors the plain path saves too: no new bytes appear.
    plain_storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in plain_saved}
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in saved}
    assert sum(storages.values()) <= sum(plain_storages.values()) - _MESSAGE_CALLS * stack_bytes


def test_unchecked_looped_layers_still_hold_their_messages(monkeypatch):
    # Off the checkpoint the gates keep their message inputs for backward, with the switch as without it.
    _, _, _, plain_held, _ = _run(monkeypatch, False, reentrant=True, unchecked=(2, 3, 4, 5))
    _, _, _, held, _ = _run(monkeypatch, True, reentrant=True, unchecked=(2, 3, 4, 5))
    assert len({t.untyped_storage().data_ptr() for t in held}) == _MESSAGE_CALLS
    assert len({t.untyped_storage().data_ptr() for t in plain_held}) == _MESSAGE_CALLS


def test_trainable_queries_keep_the_read_outside(monkeypatch):
    want = _run(monkeypatch, False, reentrant=True, trainable_queries=True)
    got = _run(monkeypatch, True, reentrant=True, trainable_queries=True)
    _assert_bit_equal(got[:2], want[:2])
    assert "model.message_input.query" in got[1]
    assert len(got[2]) == _MESSAGE_CALLS


def test_no_grad_forward_reads_eagerly(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    model.model.message_input.query.requires_grad_(False)
    ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (_BATCH, _SEQ))
    with torch.no_grad():
        on = model(input_ids=ids).logits
    monkeypatch.setenv(SWITCH, "0")
    with torch.no_grad():
        off = model(input_ids=ids).logits
    assert torch.equal(on, off)


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _installed_before_load() -> None:
    """In a fresh process: the patch installed before the family's patches with the switch unset, as a harness that sets
    it per run does, then the load's patches (block chunks, lean residual, keep-attention at their defaults), the
    trainer's reentrant checkpointing, and the trainer's keyword call. Prints digests of the loss's and each gradient's
    bytes, and the fp32 stacks the checkpoints took, switch off then on."""
    from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing  # noqa: PLC0415

    apply_inkling2_message_stacks()
    apply_inkling2_patches()
    results = []
    for enabled in (False, True):
        os.environ[SWITCH] = "1" if enabled else "0"
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
        excite_messages(model)
        model.model.message_input.query.requires_grad_(False)
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        checkpoint_inputs: list[torch.Tensor] = []
        for layer in model.model.layers:
            inner = layer._gradient_checkpointing_func

            def record(function, *args, _inner=inner, **kwargs):
                checkpoint_inputs.extend(arg for arg in args if isinstance(arg, torch.Tensor))
                return _inner(function, *args, **kwargs)

            layer._gradient_checkpointing_func = record
        messages: list[torch.Tensor] = []
        hook = model.model.message_input.register_forward_hook(lambda module, args, output: messages.append(output))
        ids = torch.randint(
            0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (_BATCH, _SEQ), generator=torch.Generator().manual_seed(1)
        )
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
        hook.remove()
        held = _held_stacks(checkpoint_inputs, messages)
        loss.backward()
        grads = {n: _digest(p.grad) for n, p in model.named_parameters() if p.grad is not None}
        loss_digest, stack_bytes = _digest(loss.detach()), sum(t.nbytes for t in held)
        results.append({"loss": loss_digest, "grads": grads, "stacks": len(held), "stack_bytes": stack_bytes})
    print(json.dumps(results))


def test_installed_before_the_family_patches(monkeypatch):
    # The lean residual's forward runs in upstream's place, so a read installed below it never ran and the looped layer
    # took the read's two tensors as its messages and attention mask.
    monkeypatch.delenv(SWITCH, raising=False)
    probe = f"from {__name__} import _installed_before_load; _installed_before_load()"
    result = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    off, on = json.loads(result.stdout.strip().splitlines()[-1])
    assert on["loss"] == off["loss"]
    assert on["grads"] == off["grads"] and any("_message_gate." in name for name in on["grads"])
    assert off["stacks"] == _MESSAGE_CALLS
    assert off["stack_bytes"] == _MESSAGE_CALLS * _BATCH * _SEQ * 4 * _HIDDEN * 4
    assert on["stacks"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
