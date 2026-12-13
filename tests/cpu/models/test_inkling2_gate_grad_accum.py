"""``HALO_GATE_GRAD_ACCUM``: the message gates and the loop pass-0 casts sum a shared fp32 state's gradient in their own
backward kernels (Triton's interpreter, in a fresh process). The tiny looped model (sliding and full looped layers,
passes 0-2, the MLP gate) gives the logits, every adapter gradient and every slotted state's gradient of the switch
off, bit for bit, under a reentrant checkpoint and unchecked; summing the same gradients in another order does not."""

from __future__ import annotations

import contextlib
import os

import pytest
import torch
from peft import LoraConfig, get_peft_model

import halo.kernels.grad_slot as grad_slot
import halo.kernels.inkling2_message_gate as message_gate
import halo.models.families.inkling2_lean_residual as lean_residual
from halo.kernels.grad_slot import GradSlot, uses_gate_grad_accum
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SWITCH = "HALO_GATE_GRAD_ACCUM"
_MARKER = "GATE_GRAD_ACCUM_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_INKLING2_FUSED"] = "1"
from tests.cpu.models.test_inkling2_gate_grad_accum import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""
_SMALL_MODEL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}


def test_the_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert uses_gate_grad_accum()
    monkeypatch.setenv(SWITCH, "0")
    assert not uses_gate_grad_accum()


def _bool_masks() -> None:
    """This Triton interpreter refuses a mask held as a non-bool array; the compiled kernels take it."""
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle  # noqa: PLC0415 - interpreter only

    load, store = InterpreterBuilder.create_masked_load, InterpreterBuilder.create_masked_store

    def _bool(mask):
        return TensorHandle(mask.data.astype(bool), mask.dtype.scalar)

    InterpreterBuilder.create_masked_load = lambda self, ptrs, mask, *rest: load(self, ptrs, _bool(mask), *rest)
    InterpreterBuilder.create_masked_store = lambda self, ptrs, value, mask, *rest: store(
        self, ptrs, value, _bool(mask), *rest
    )


def _recording_slots(record: list[torch.Tensor]):
    """``grad_slots`` that also records, switch on or off, the gradient autograd hands each would-be slotted state."""
    real = grad_slot.grad_slots

    @contextlib.contextmanager
    def recording(*tensors):
        for t in tensors:
            if t is not None and t.requires_grad and t.dtype == torch.float32:
                t.register_hook(lambda g: record.append(g.detach().clone()))
        with real(*tensors):
            yield

    return recording


_PARTS: dict[int, list[torch.Tensor]] = {}


def _settle_mutant(slot: GradSlot, buffer: torch.Tensor):
    """A mutant slot: every consumer writes a fresh buffer, and the last sums them in reverse arrival order."""
    parts = _PARTS.setdefault(id(slot), [])
    parts.append(buffer)
    slot.arrived += 1
    if slot.arrived < slot.expected:
        return None
    del _PARTS[id(slot)]
    slot.arrived = 0
    total = parts[-1]
    for part in reversed(parts[:-1]):
        total = total + part
    return total


def model_findings(dtype_name: str, checkpointed: bool, mutant: bool = False) -> list[str]:
    """The tiny looped model with LoRA, switch off against on: logits, adapter gradients and the slotted states'
    gradients (in backward order) ``torch.equal``; slots used, and some of them summed in a kernel. As a ``mutant``,
    the slots sum in reverse order instead, which must differ."""
    apply_inkling2_patches()
    _bool_masks()
    record: list[torch.Tensor] = []
    lean_residual.grad_slots = _recording_slots(record)
    counts = {"none": 0, "kernel_adds": 0}
    real_settle, real_slot_grad = GradSlot.settle, message_gate._slot_grad

    def settle(self, buffer):
        out = real_settle(self, buffer)
        counts["none"] += out is None
        return out

    def slot_grad(slot, like):
        out = real_slot_grad(slot, like)
        counts["kernel_adds"] += out[1]
        return out

    if mutant:
        GradSlot.settle = _settle_mutant
    else:
        GradSlot.settle = settle
    message_gate._slot_grad = slot_grad
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=_SMALL_MODEL)
    excite_messages(model)
    target = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    model.to(getattr(torch, dtype_name))
    model.train()
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.enable_input_require_grads()
    model.config._attn_implementation = "eager"
    documents = (20, 33, 11)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    ids = torch.randint(3, 500, (1, sum(documents)), generator=torch.Generator().manual_seed(1))

    def run(switch: str):
        os.environ[SWITCH] = switch
        record.clear()
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
        logits.float().square().mean(-1).sum().backward()
        grads = [p.grad.clone() for _, p in sorted(model.named_parameters()) if p.grad is not None]
        return logits.detach(), grads, list(record)

    label = f"{dtype_name} checkpointed={checkpointed}"
    off = run("0")
    if counts["none"] or counts["kernel_adds"]:
        return [f"{label}: slots used with the switch off"]
    on = run("1")
    found = []
    if not torch.equal(off[0], on[0]):
        found.append(f"{label}: logits differ")
    if not off[1] or len(off[1]) != len(on[1]):
        found.append(f"{label}: {len(off[1])} adapter gradients off, {len(on[1])} on")
    found += [
        f"{label}: adapter gradient {i} differs"
        for i, (a, b) in enumerate(zip(off[1], on[1], strict=False))
        if not torch.equal(a, b)
    ]
    if len(off[2]) != len(on[2]) or len(off[2]) < 10:
        found.append(f"{label}: {len(off[2])} slotted gradients off, {len(on[2])} on")
    differ = [i for i, (a, b) in enumerate(zip(off[2], on[2], strict=False)) if not torch.equal(a, b)]
    signs = [
        i for i, (a, b) in enumerate(zip(off[2], on[2], strict=False)) if not torch.equal(a.signbit(), b.signbit())
    ]
    if mutant:
        return [] if differ else [f"{label}: summing in reverse order changed no gradient"]
    if differ:
        found.append(f"{label}: slotted gradients {differ} of {len(off[2])} differ")
    if signs:
        found.append(f"{label}: slotted gradients {signs} differ in a sign (zeros included)")
    if not counts["none"] or not counts["kernel_adds"]:
        found.append(f"{label}: slots unused ({counts})")
    return found


def _findings(check: str, *args) -> list[str]:
    return probe_findings(_PROBE.format(check=check, args=", ".join(repr(a) for a in args)), _MARKER)


@pytest.mark.parametrize("checkpointed", [True, False])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_the_gate_gradient_sums_are_bit_equal(dtype_name, checkpointed):
    assert _findings("model_findings", dtype_name, checkpointed) == []


def test_another_summation_order_is_caught():
    assert _findings("model_findings", "float32", True, True) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
