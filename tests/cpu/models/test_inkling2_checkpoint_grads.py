#!/usr/bin/env python
"""Bit-equality of two gradient-copy switches under reentrant checkpointing, on against off:
``HALO_CKPT_AUTOGRAD_GRAD`` (the checkpoint takes its inputs' gradients from their ``AccumulateGrad`` pre-hooks, so a
strided gradient is not copied into ``.grad``) and ``HALO_RESID_READ_DBLOCK_ACCUM`` (a recomputed layer's two block
reads sum their block-state gradients in the read kernel instead of autograd's separate add)."""

from __future__ import annotations

import functools
import os

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint

from halo.models import gradient_checkpointing as gc_module
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.repo import probe_findings

_MARKER = "CHECKPOINT_GRAD_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_INKLING2_FUSED"] = "1"
from tests.cpu.models.test_inkling2_checkpoint_grads import model_findings
print({_MARKER!r} + "|".join(model_findings({{unchecked!r}})))
"""
_SEQ = 24
_SWITCHES = ("HALO_CKPT_AUTOGRAD_GRAD", "HALO_RESID_READ_DBLOCK_ACCUM")


class _Toy(nn.Module):
    """Takes ``x`` ``[4, 6]`` and hands it a gradient that is a strided slice of a larger one."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(12, 6))

    def forward(self, x, y):
        return torch.cat([x, y], dim=-1) @ self.weight


def _toy_run(monkeypatch, enabled: bool):
    monkeypatch.setenv("HALO_CKPT_AUTOGRAD_GRAD", "1" if enabled else "0")
    torch.manual_seed(0)
    module = _Toy()
    seen = []
    module.weight.register_post_accumulate_grad_hook(lambda param: seen.append(param.grad.clone()))
    checkpoint = scoped_checkpoint_func(functools.partial(torch_checkpoint.checkpoint, use_reentrant=True))
    x, y = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6, requires_grad=True)
    out = checkpoint(module, x * 1.0, y * 1.0)
    out.square().sum().backward()
    return x.grad, y.grad, module.weight.grad, seen


def test_the_captured_checkpoint_gradients_are_bit_equal(monkeypatch):
    calls = []
    original = gc_module._take_gradient
    monkeypatch.setattr(gc_module, "_take_gradient", lambda *args: calls.append(1) or original(*args))
    want = _toy_run(monkeypatch, False)
    assert not calls
    got = _toy_run(monkeypatch, True)
    assert len(calls) == 2
    for a, b in zip(got[:3], want[:3], strict=True):
        assert torch.equal(a, b)
    # The parameter keeps its own AccumulateGrad and its hooks.
    assert len(got[3]) == len(want[3]) == 1 and torch.equal(got[3][0], want[3][0])


def test_a_non_reentrant_checkpoint_is_left_alone(monkeypatch):
    monkeypatch.setenv("HALO_CKPT_AUTOGRAD_GRAD", "1")
    calls = []
    monkeypatch.setattr(gc_module, "_take_gradient", lambda *args: calls.append(1) or (None,))
    checkpoint = scoped_checkpoint_func(functools.partial(torch_checkpoint.checkpoint, use_reentrant=False))
    x = torch.randn(4, 6, requires_grad=True)
    checkpoint(lambda t: t.square(), x * 1.0).sum().backward()
    assert not calls and x.grad is not None


def _round_to_nearest_bf16() -> None:
    """This Triton interpreter truncates an fp32 value cast to bf16 where the compiled kernels round to nearest even, as
    torch's own bf16 add does; the interpreter's casts take torch's rounding so the in-kernel sum meets autograd's."""
    import numpy as np  # noqa: PLC0415 - interpreter only
    import triton.language as tl  # noqa: PLC0415 - interpreter only
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle  # noqa: PLC0415 - interpreter only

    cast = InterpreterBuilder.cast_impl

    def rounded(self, src, dst_type):
        if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
            data = torch.from_numpy(np.ascontiguousarray(src.data)).to(torch.bfloat16).view(torch.int16).numpy()
            return TensorHandle(data.view(np.uint16), tl.bfloat16)
        return cast(self, src, dst_type)

    InterpreterBuilder.cast_impl = rounded


def model_findings(unchecked: tuple[int, ...]) -> list[str]:
    """In the interpreter: a tiny bf16 Inkling-2-Mini under Halo's scoped reentrant checkpointing, each switch and both
    on against both off: loss and every parameter gradient ``torch.equal``; with the read switch on, some recomputed
    read pair summed its gradients in the kernel."""
    from halo.kernels import inkling2_residual_read as read_module  # noqa: PLC0415 - Triton under the interpreter
    from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415
    from halo.models.families.inkling2_block_chunks import apply_inkling2_block_chunks, tracker  # noqa: PLC0415
    from halo.models.gradient_checkpointing import install_recompute_scopes  # noqa: PLC0415
    from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415
    from tests.cpu.models.test_inkling2_packed_grads import _bool_masks  # noqa: PLC0415

    apply_inkling2_patches()
    apply_inkling2_block_chunks()
    _bool_masks()
    _round_to_nearest_bf16()
    pairs = []
    pair_init = read_module.BlockGradPair.__init__

    def tracked_init(self):
        pair_init(self)
        pairs.append(self)

    read_module.BlockGradPair.__init__ = tracked_init

    def run(flags: dict[str, str]):
        for name in _SWITCHES:
            os.environ[name] = flags.get(name, "0")
        tracker.verified = False
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(torch.bfloat16).train()
        excite_messages(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        install_recompute_scopes(model)
        for index, layer in enumerate(model.model.layers):
            layer.gradient_checkpointing = index not in unchecked
        ids = torch.randint(
            0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (2, _SEQ), generator=torch.Generator().manual_seed(1)
        )
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    found = []
    want_loss, want = run({})
    for label, flags in (
        ("a", {_SWITCHES[0]: "1"}),
        ("b", {_SWITCHES[1]: "1"}),
        ("ab", {_SWITCHES[0]: "1", _SWITCHES[1]: "1"}),
    ):
        pairs.clear()
        loss, grads = run(flags)
        if not torch.equal(loss, want_loss) or grads.keys() != want.keys() or not grads:
            found.append(f"{label} unchecked={unchecked}: loss or gradient set differs")
            continue
        found += [f"{label} unchecked={unchecked}: {n} differs" for n in grads if not torch.equal(grads[n], want[n])]
        summed = [pair for pair in pairs if pair.readers == 2 and pair.taken]
        if ("b" in label) != bool(summed):
            found.append(f"{label} unchecked={unchecked}: {len(summed)} pairs summed in the kernel")
        if any(pair.stash is not None for pair in pairs):
            found.append(f"{label} unchecked={unchecked}: a pair kept its stash")
    return found


@pytest.mark.parametrize("unchecked", [(), (1, 3)])
def test_the_model_gradients_are_bit_equal(unchecked):
    assert probe_findings(_PROBE.format(unchecked=unchecked), _MARKER) == []


def test_the_switches_are_on_by_default(monkeypatch):
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising=False)
    assert gc_module.uses_checkpoint_grad_capture()
    monkeypatch.setenv("HALO_CKPT_AUTOGRAD_GRAD", "0")
    assert not gc_module.uses_checkpoint_grad_capture()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
