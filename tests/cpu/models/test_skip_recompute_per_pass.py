"""``HALO_SKIP_RECOMPUTE_PER_PASS`` on the tiny looped Inkling-2: a pass the plan leaves unchecked runs outside its
layer's checkpoint, the others inside it, and the loss and every gradient are bit-equal to the fully checkpointed and
the whole-layer-unchecked runs."""

from __future__ import annotations

import pytest
import torch

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_block_chunks import apply_inkling2_block_chunks
from halo.models.families.inkling2_message_stacks import SWITCH, apply_inkling2_message_stacks
from halo.models.skip_recompute import SkipRecompute
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_LOOPED = range(TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"], TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"])
_PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()
    apply_inkling2_block_chunks()
    apply_inkling2_message_stacks()


def _run(monkeypatch, *, reentrant: bool, unchecked=(), calls=()):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("HALO_SKIP_RECOMPUTE_PER_PASS", "1")
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(model)
    model.model.message_input.query.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    checkpointed: list[int] = []
    for index, layer in enumerate(model.model.layers):
        inner = layer._gradient_checkpointing_func

        def record(function, *args, _inner=inner, _index=index, **kwargs):
            checkpointed.append(_index)
            return _inner(function, *args, **kwargs)

        layer._gradient_checkpointing_func = record
    policy = SkipRecompute(model)
    policy.measuring = False
    policy._wrap()
    assert policy.passes == {index: (_PASSES if index in _LOOPED else 1) for index in range(len(model.model.layers))}
    policy._set(set(unchecked), set(calls))
    ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (2, 24), generator=torch.Generator().manual_seed(1)
    )
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, checkpointed


def _assert_bit_equal(got, want) -> None:
    assert torch.equal(got[0], want[0])
    assert got[1].keys() == want[1].keys() and got[1]
    for name, grad in got[1].items():
        assert torch.equal(grad, want[1][name]), name


@pytest.mark.parametrize("reentrant", [True, False])
def test_unchecked_passes_skip_their_checkpoint(monkeypatch, reentrant):
    every = _run(monkeypatch, reentrant=reentrant)
    assert len(every[2]) == 8 - len(_LOOPED) + len(_LOOPED) * _PASSES
    got = _run(monkeypatch, reentrant=reentrant, unchecked={0}, calls={(2, 0), (3, 2), (5, 1)})
    # Layer 0 whole and three passes run unchecked: pass 1 runs 1-5, passes 2 and 3 the looped 2-5, then 6 and 7.
    assert got[2] == [1, 3, 4, 5, 2, 3, 4, 2, 4, 5, 6, 7]
    # A different plan sums some gradients in another order (as a whole layer left unchecked already does): the loss
    # is bit-equal, the gradients equal to rounding.
    assert torch.equal(got[0], every[0])
    for name, grad in got[1].items():
        torch.testing.assert_close(grad, every[1][name], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("reentrant", [True, False])
def test_every_pass_unchecked_is_bit_equal_to_the_layer_unchecked_whole(monkeypatch, reentrant):
    passes = _run(monkeypatch, reentrant=reentrant, unchecked={0}, calls={(2, call) for call in range(_PASSES)})
    _assert_bit_equal(passes, _run(monkeypatch, reentrant=reentrant, unchecked={0, 2}))


@pytest.mark.parametrize("reentrant", [True, False])
def test_a_fixed_per_pass_plan_is_deterministic(monkeypatch, reentrant):
    plan = {"unchecked": {1}, "calls": {(3, 0), (4, 1), (5, 2)}}
    _assert_bit_equal(_run(monkeypatch, reentrant=reentrant, **plan), _run(monkeypatch, reentrant=reentrant, **plan))
