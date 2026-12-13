"""``HALO_KEEP_ATTN``: a checkpointed layer keeps its attention output and normalizer from the first forward, and its
recompute takes them instead of running the attention forward kernel again. Under Triton's interpreter in a fresh
process (``TRITON_INTERPRET`` is read at kernel definition): a tiny Inkling-2-Mini with LoRA, reentrant checkpointing and
three passes of its looped layers, checkpointed as the trainer does it, gives bit-equal logits, loss and gradients with the switch on and off, and on, the
forward kernel runs once per layer call instead of twice; and a kept output changed in place is not reused."""

import os
from collections import Counter
from contextlib import contextmanager

import pytest
import torch
from peft import LoraConfig, get_peft_model
from triton.runtime.interpreter import InterpretedFunction

import halo.models.attention.inkling2_relative_flex as relative_flex
from halo.kernels.relative_attention import RelativeAttention
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.inkling2 import excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_MARKER = "KEEP_ATTENTION_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_keep_attention import {{check}}
print({_MARKER!r} + "|".join({{check}}()))
"""


@contextmanager
def _kernel_calls():
    """Attention kernels launched, by kernel name, over the block."""
    launched, run = Counter(), InterpretedFunction.run

    def counting(self, *args, **kwargs):
        if self.fn.__module__.endswith("relative_attention"):
            launched[self.fn.__name__] += 1
        return run(self, *args, **kwargs)

    InterpretedFunction.run = counting
    try:
        yield launched
    finally:
        InterpretedFunction.run = run


def _attention_kernel_only():
    """The fused switch on for the attention alone, so the probe isolates its kernel from the others."""
    fused_flag = relative_flex.fused_flag

    def attention_on(*tensors, **kwargs):
        os.environ["HALO_INKLING2_FUSED"] = "1"
        try:
            return fused_flag(*tensors, **kwargs)
        finally:
            os.environ["HALO_INKLING2_FUSED"] = "0"

    os.environ["HALO_INKLING2_FUSED"] = "0"
    relative_flex.fused_flag = attention_on


def model_findings() -> list[str]:
    apply_inkling2_patches()
    relative_flex.register_inkling2_relative_flex()
    _attention_kernel_only()
    torch.manual_seed(0)
    overrides = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=overrides)
    excite_messages(model)
    target = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    # As the trainer enables it: each checkpoint frame in a recompute scope, which carries the kept tensors.
    enable_scoped_gradient_checkpointing(model.train(), gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.config._attn_implementation = relative_flex.INKLING2_RELATIVE_FLEX
    documents = (20, 33, 11)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    ids = torch.randint(3, 500, (1, sum(documents)), generator=torch.Generator().manual_seed(1))

    def run(flag: str):
        os.environ["HALO_KEEP_ATTN"] = flag
        model.zero_grad(set_to_none=True)
        with _kernel_calls() as launched:
            logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
            loss = logits.float().square().mean(-1).sum()
            loss.backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return launched, logits.detach(), loss.detach(), grads

    off_calls, want_logits, want_loss, want = run("0")
    on_calls, got_logits, got_loss, got = run("1")
    findings = []
    forward_off, forward_on = off_calls["_forward_kernel"], on_calls["_forward_kernel"]
    if not forward_off or forward_off != 2 * forward_on:
        findings.append(f"forward kernel ran {forward_off} times off and {forward_on} on; on should be half")
    if not off_calls["_dq_kernel"] or off_calls["_dq_kernel"] != on_calls["_dq_kernel"]:
        findings.append(f"query-gradient kernel ran {off_calls['_dq_kernel']} off, {on_calls['_dq_kernel']} on")
    if not torch.equal(want_logits, got_logits):
        findings.append("logits differ")
    if not torch.equal(want_loss, got_loss):
        findings.append(f"loss {want_loss.item()} off, {got_loss.item()} on")
    if want.keys() != got.keys() or not any("relative_position_bias" in n for n in got):
        findings.append(f"gradient sets differ: {sorted(want.keys() ^ got.keys())}")
    findings += [
        f"{name} differs" for name in sorted(want.keys() & got.keys()) if not torch.equal(want[name], got[name])
    ]
    return findings


def changed_output_findings() -> list[str]:
    """A kept output changed in place since its first forward is not reused: the forward kernel runs again."""
    torch.manual_seed(0)
    batch, heads, length, dim, extent = 1, 2, 24, 16, 8
    q, k, v = (torch.randn(batch, heads, length, dim) for _ in range(3))
    bias = torch.randn(batch, heads, length, extent)
    sinks = torch.randn(batch, heads, length, 1)
    first = torch.zeros(batch, length, dtype=torch.int32)
    last = torch.full((batch, length), length - 1, dtype=torch.int32)
    valid = torch.ones(batch, length, dtype=torch.int32)
    args = (q, k, v, bias, sinks, first, last, valid, dim**-0.5, None, None)
    keep: dict = {}
    findings = []
    with torch.no_grad(), _kernel_calls() as launched:
        out = RelativeAttention.apply(*args, keep)
        reused = RelativeAttention.apply(*args, keep)
        if launched["_forward_kernel"] != 1 or reused.data_ptr() != out.data_ptr():
            findings.append(f"an unchanged kept output was not reused: {dict(launched)}")
        want = out.clone()
        RelativeAttention.apply(*args, keep)  # the slot was taken: this call runs the kernel and keeps anew
        keep[next(iter(keep))][0].mul_(2.0)
        again = RelativeAttention.apply(*args, keep)
        if launched["_forward_kernel"] != 3 or not torch.equal(again, want):
            findings.append(f"a kept output changed in place was reused: {dict(launched)}")
    return findings


@pytest.mark.parametrize("check", ["model_findings", "changed_output_findings"])
def test_kept_attention_is_bit_equal_and_skips_the_forward_kernel_in_the_recompute(check):
    assert probe_findings(_PROBE.format(check=check), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(("value", "want"), [(None, True), ("1", True), ("0", False)])
def test_keep_attention_is_on_by_default(monkeypatch, value, want):
    if value is None:
        monkeypatch.delenv("HALO_KEEP_ATTN", raising=False)
    else:
        monkeypatch.setenv("HALO_KEEP_ATTN", value)
    monkeypatch.setattr(relative_flex, "layer_cuda_graphs_enabled", lambda: False)
    monkeypatch.setattr(relative_flex, "full_graphs", [False])
    assert relative_flex.keeps_attention() is want
