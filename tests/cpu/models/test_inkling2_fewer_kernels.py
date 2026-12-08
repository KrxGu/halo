"""``HALO_FEWER_KERNELS``: LoRA's scale fused into its add rounds as PEFT's multiply-then-add does, over every bf16
``b`` and special values of ``a``; and a tiny Inkling-2-Mini with LoRA gives bit-equal logits, loss and gradients with
the switch on and off, with fewer launches on: one multiply fewer per LoRA call, and no query, scale or tap gradient
reduction for the frozen residual-read queries, L2-clip scales and short-convolution taps. The Triton half runs in a
fresh process under the interpreter (``TRITON_INTERPRET`` is read at kernel definition), which takes fp32 only."""

import os
from collections import Counter
from contextlib import contextmanager

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from triton.runtime.interpreter import InterpretedFunction

from halo.kernels.inkling2_residual_read import AttentionResidualRead
from halo.kernels.l2_clip import l2_clip
from halo.kernels.short_conv import short_conv

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.param_roles import fp32_pinned_names
from halo.models.peft_adapters import _exact_scaled_add, patch_lora_scaled_add
from tests.common.inkling2 import excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

pytestmark = pytest.mark.cpu

_MARKER = "FEWER_KERNELS_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_fewer_kernels import triton_findings
print({_MARKER!r} + "|".join(triton_findings()))
"""
_TARGET = r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0, 64.0])
def test_fused_scale_rounds_as_multiply_then_add(alpha):
    every_b = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    special = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e-40, -1e-40, 9.2e-41, 3.0e38, -3.0e38, 1.0, -1.0]
    ).to(torch.bfloat16)
    noise = torch.randn(48, generator=torch.Generator().manual_seed(0)).mul(1e3).to(torch.bfloat16)
    a = torch.cat([special, noise])[:, None].expand(-1, every_b.numel())
    b = every_b[None].expand_as(a)
    want = a + b * alpha
    got = torch.add(a, b, alpha=alpha)
    # A fused multiply-add keeps 2**k * b past fp32's range, where the multiply overflows to inf first; LoRA outputs
    # never come within a factor 2**k of bf16's largest value.
    in_range = (b.float().abs() * alpha) < torch.finfo(torch.float32).max
    differ = (_bits(want) != _bits(got)) & in_range & ~(want.isnan() & got.isnan())
    assert not differ.any(), f"{int(differ.sum())} values differ, first a={a[differ][0]} b={b[differ][0]}"


def test_scaled_add_applies_only_to_exact_scales():
    assert [_exact_scaled_add(s) for s in (1.0, 2.0, 4.0, 0.5, 3.0, 2.5, 0.0)] == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def _tiny_mini(dtype: torch.dtype):
    apply_inkling2_patches()
    patch_lora_scaled_add()
    torch.manual_seed(0)
    overrides = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=overrides)
    excite_messages(model)
    pins = fp32_pinned_names(model)
    for name, param in model.named_parameters():
        if name not in pins:
            param.data = param.data.to(dtype)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_TARGET, init_lora_weights=False))
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.data = param.data.to(dtype)
    enable_scoped_gradient_checkpointing(model.train(), gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func)] += 1
        return func(*args, **(kwargs or {}))


@contextmanager
def _ops():
    with _Ops() as mode:
        yield mode.ops


def _run(model, flag: str, counting):
    os.environ["HALO_FEWER_KERNELS"] = flag
    documents = (20, 33, 11)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    ids = torch.randint(3, 500, (1, sum(documents)), generator=torch.Generator().manual_seed(1))
    model.zero_grad(set_to_none=True)
    try:
        with counting() as launched:
            logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
            loss = logits.float().square().mean(-1).sum()
            loss.backward()
    finally:
        del os.environ["HALO_FEWER_KERNELS"]
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return launched, logits.detach(), loss.detach(), grads


def _equal_findings(off, on) -> list[str]:
    (_, want_logits, want_loss, want), (_, got_logits, got_loss, got) = off, on
    findings = []
    if not torch.equal(want_logits, got_logits):
        findings.append("logits differ")
    if not torch.equal(want_loss, got_loss):
        findings.append(f"loss {want_loss.item()} off, {got_loss.item()} on")
    if want.keys() != got.keys() or not any("lora_B" in n for n in got):
        findings.append(f"gradient sets differ: {sorted(want.keys() ^ got.keys())}")
    findings += [f"{n} differs" for n in sorted(want.keys() & got.keys()) if not torch.equal(want[n], got[n])]
    return findings


def _lora_calls(model) -> int:
    return sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A.default"))


def test_bf16_lora_is_bit_equal_with_one_multiply_fewer_per_call(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_FUSED", "0")
    model = _tiny_mini(torch.bfloat16)
    model.config._attn_implementation = "eager"
    calls = Counter()
    for module in model.modules():
        if type(module).__name__ == "Linear" and hasattr(module, "lora_A"):
            module.register_forward_hook(lambda *_: calls.update(["lora"]))
    _run(model, "0", _ops)  # the first forward builds what later ones reuse
    calls.clear()
    off = _run(model, "0", _ops)
    forward_calls, calls["lora"] = calls["lora"], 0
    on = _run(model, "1", _ops)
    assert _equal_findings(off, on) == []
    assert forward_calls == calls["lora"] > _lora_calls(model)  # loop passes and the recompute call each layer again
    changed = {op: off[0][op] - on[0][op] for op in off[0].keys() | on[0].keys() if off[0][op] != on[0][op]}
    # Each forward call drops its multiply; each backward call still scales the gradient once, as aten.mul.Scalar
    # where PEFT's ran aten.mul.Tensor.
    backward_calls = changed.get("aten.mul.Tensor", 0) - forward_calls
    assert backward_calls > 0
    assert changed == {"aten.mul.Tensor": forward_calls + backward_calls, "aten.mul.Scalar": -backward_calls}


def _kernel_cases(trained: bool) -> dict:
    """Each kernel's call over seeded inputs; its parameter-like input (residual-read queries, clip scale, convolution
    taps) frozen as under LoRA, or ``trained``."""
    g = torch.Generator().manual_seed(0)

    def rand(*shape, grad=True, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).requires_grad_(grad)

    return {
        "read": (AttentionResidualRead.apply, (rand(2, 40, 3, 64), rand(2, 40, 64), rand(2, 64, grad=trained), 1e-6)),
        "clip": (l2_clip, (rand(2, 40, 4, 16, scale=2.0), 1.0, rand(4, 16, grad=trained))),
        "conv": (short_conv, (rand(1, 40, 64), rand(4, 64, grad=trained), 3.0)),
    }


def _kernel_run(flag: str, call, inputs):
    os.environ["HALO_FEWER_KERNELS"] = flag
    launched, run = Counter(), InterpretedFunction.run

    def counting(self, *args, **kwargs):
        launched[self.fn.__name__] += 1
        with _disable_current_modes():
            return run(self, *args, **kwargs)

    InterpretedFunction.run = counting
    try:
        with _ops() as ops:
            out = call(*inputs)
            out.square().sum().backward()
    finally:
        InterpretedFunction.run = run
        del os.environ["HALO_FEWER_KERNELS"]
    grads = [t.grad.clone() if isinstance(t, torch.Tensor) and t.grad is not None else None for t in inputs]
    for t in inputs:
        if isinstance(t, torch.Tensor):
            t.grad = None
    return launched, ops, out.detach(), grads


def triton_findings() -> list[str]:
    findings = []
    for trained in (False, True):
        for name, (call, inputs) in _kernel_cases(trained).items():
            (k_off, ops_off, out_off, g_off), (k_on, ops_on, out_on, g_on) = (
                _kernel_run("0", call, inputs),
                _kernel_run("1", call, inputs),
            )
            tag = f"{name} {'trained' if trained else 'frozen'}"
            if not torch.equal(out_off, out_on):
                findings.append(f"{tag}: outputs differ")
            for i, (want, got) in enumerate(zip(g_off, g_on, strict=True)):
                if (want is None) != (got is None) or (want is not None and not torch.equal(want, got)):
                    findings.append(f"{tag}: gradient {i} differs")
            dropped = {k: ops_off[k] - ops_on.get(k, 0) for k in ops_off if ops_off[k] != ops_on.get(k, 0)}
            kernels = {k: k_off[k] - k_on.get(k, 0) for k in k_off if k_off[k] != k_on.get(k, 0)}
            if trained and (dropped or kernels):
                findings.append(f"{tag}: launches changed with the input trained: {dropped} {kernels}")
            if not trained and not (dropped or kernels):
                findings.append(f"{tag}: no launch dropped")
            if not trained and name == "read" and kernels != {"_dquery_kernel": 1}:
                findings.append(f"{tag}: kernels dropped {kernels}")
    return findings


def test_triton_kernels_skip_frozen_gradients_bit_equal():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
