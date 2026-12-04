"""Inkling 2's fused Triton kernels and their switch: on by default with CUDA and off under ``0``, the upstream code
wherever a kernel cannot take the input, and, under the interpreter in a fresh process (``TRITON_INTERPRET`` is read at
kernel definition), every kernel against the upstream code it replaces in outputs and gradients, and a tiny
Inkling-2-Mini's loss and gradients with the switch on against off, under reentrant checkpointing, three passes of the
looped layers, and with LoRA."""

import importlib.util
import os
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from triton.runtime.interpreter import InterpretedFunction

import halo.kernels.l2_clip as l2_clip_module
from halo.kernels.fused_flag import fused_flag
from halo.kernels.softcapped_swiglu import softcapped_swiglu
from halo.models.attention.inkling2_relative_flex import _fuses_attention
from halo.models.families import inkling2 as family
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_TEXT,
    excite_messages,
    tiny_inkling2_loop_config,
)
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

FLAG = "HALO_INKLING2_FUSED"
KERNEL_MODULES = ("softcapped_swiglu", "l2_clip", "short_conv", "inkling2_residual_read", "inkling2_message_gate")
_MARKER = "FUSED_KERNEL_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_fused_kernels import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""
# Both signs past the caps (4 and 25), the caps themselves, zero, and the saturated tails of sigmoid and tanh.
_EXTREMES = (-1e4, -100.0, -25.0, -4.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 4.0, 25.0, 100.0, 1e4)
# rtol, and atol as a fraction of the largest reference value: a bf16 rounding flip moves an entry by 2**-8.
_TOLERANCE = {torch.float32: (1e-4, 1e-5), torch.bfloat16: (2e-2, 2e-2)}
# A model's gradients: rtol and atol fraction. The kernels sum in another order than eager does; the fused SwiGLU's
# fp32 tanh differs from eager's in the last bits.
_MODEL_TOLERANCE = (1e-3, 1e-4)


class _KernelRan(Exception):
    pass


def _stub(*args, **kwargs):
    raise _KernelRan


def test_the_switch_is_on_by_default_with_cuda_and_zero_turns_it_off(monkeypatch):
    x = torch.zeros(1)
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not fused_flag(x)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert fused_flag(x)
    monkeypatch.setenv(FLAG, "0")
    assert not fused_flag(x)
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.delenv("TRITON_INTERPRET")
    assert not fused_flag(x)  # a CPU tensor outside the interpreter


def _interpreted(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("TRITON_INTERPRET", "1")


def test_a_missing_triton_a_dtype_or_a_width_the_kernels_cannot_take_runs_the_upstream_code(monkeypatch):
    _interpreted(monkeypatch)
    x = torch.zeros(2, 4, 8)
    assert fused_flag(x, power_of_two=(8,))
    assert not fused_flag(x.double())
    assert not fused_flag(x, x.long())
    assert not fused_flag(x, power_of_two=(6,))
    assert not fused_flag(x, power_of_two=(2048,), max_width=1024)
    assert not fused_flag(x, power_of_two=(0,))
    assert not fused_flag(x, x.to("meta"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert not fused_flag(x)


def test_the_clip_runs_upstream_for_a_head_width_dtype_or_scale_it_cannot_take(monkeypatch):
    _interpreted(monkeypatch)
    family.apply_inkling2_patches()
    monkeypatch.setattr(l2_clip_module, "l2_clip", _stub)
    for width, dtype in ((8, torch.float64), (6, torch.float32), (2048, torch.float32)):
        x = torch.randn(2, 3, 2, width).to(dtype)
        plain = loop_modeling.Inkling2LoopL2Clip(4.0)
        scaled = loop_modeling.Inkling2LoopScaledL2Clip(2, width, 4.0)
        assert plain(x).shape == scaled(x).shape == x.shape
    with pytest.raises(_KernelRan):
        loop_modeling.Inkling2LoopL2Clip(4.0)(torch.randn(2, 3, 2, 8))
    with pytest.raises(_KernelRan):
        loop_modeling.Inkling2LoopScaledL2Clip(2, 8, 4.0)(torch.randn(2, 3, 2, 8))
    # A scale of other heads than the input's runs upstream, which broadcasts it.
    loop_modeling.Inkling2LoopScaledL2Clip(1, 8, 4.0)(torch.randn(2, 3, 2, 8))


def test_the_read_the_gate_and_the_convolution_pick_their_kernels_by_shape(monkeypatch):
    _interpreted(monkeypatch)
    blocks, partial, queries = torch.zeros(1, 3, 4, 8), torch.zeros(1, 3, 8), torch.zeros(4, 8)
    assert family._fuses_read(blocks, partial, queries)
    assert not family._fuses_read(torch.zeros(1, 3, 7, 8), partial, queries)
    assert not family._fuses_read(blocks, partial, torch.zeros(5, 8))
    assert not family._fuses_read(blocks, partial.double(), queries)
    assert not family._fuses_read(blocks, partial[:, :2], queries)
    assert family._fuses_gate(partial, partial)
    assert not family._fuses_gate(partial, partial[..., :4])
    assert not family._fuses_gate(partial, partial.double())
    hidden = torch.zeros(1, 5, 12)
    assert family._fuses_convolution(hidden, None, None, {}, (hidden,), (4,))
    assert not family._fuses_convolution(hidden, None, None, {}, (hidden,), (3,))
    assert not family._fuses_convolution(hidden, None, None, {}, (hidden.double(),), (4,))
    assert not family._fuses_convolution(hidden[0], None, None, {})
    assert not family._fuses_convolution(hidden, object(), None, {})
    assert not family._fuses_convolution(hidden, None, torch.ones(1, 5), {})


def test_the_attention_kernel_needs_a_head_width_it_tiles_and_whole_head_groups(monkeypatch):
    _interpreted(monkeypatch)
    bias, sinks = torch.zeros(1, 4, 5, 3), torch.zeros(1, 4, 5, 1)

    def heads(count, dim):
        return torch.zeros(1, count, 5, dim)

    q, kv = heads(4, 16), heads(2, 16)
    assert _fuses_attention(q, kv, kv, bias, sinks)
    for dim in (8, 24):
        assert not _fuses_attention(heads(4, dim), heads(2, dim), heads(2, dim), bias, sinks)
    assert not _fuses_attention(q, torch.zeros(1, 3, 5, 16), torch.zeros(1, 3, 5, 16), bias, sinks)
    assert not _fuses_attention(q, kv, kv.double(), bias, sinks)


@contextmanager
def _launches():
    """The kernel modules launched from, counted over the block."""
    launched, run = Counter(), InterpretedFunction.run

    def counting(self, *args, **kwargs):
        launched[self.fn.__module__.rsplit(".", 1)[-1]] += 1
        return run(self, *args, **kwargs)

    InterpretedFunction.run = counting
    try:
        yield launched
    finally:
        InterpretedFunction.run = run


def _close(got: torch.Tensor, want: torch.Tensor, rtol: float, atol_fraction: float) -> bool:
    got, want = got.float(), want.float()
    atol = 1e-7 + atol_fraction * (want.abs().max().item() if want.numel() else 0.0)
    return bool(torch.isfinite(got).all()) and torch.allclose(got, want, rtol=rtol, atol=atol)


def _flag_run(value: str, call, inputs, module):
    """``(kernels launched, output, gradients of the inputs and the module's parameters)`` of ``call`` with the switch at
    ``value``."""
    os.environ[FLAG] = value
    inputs = [t.detach().clone().requires_grad_() for t in inputs]
    module.zero_grad(set_to_none=True)
    with _launches() as launched:
        out = call(*inputs)
    out = torch.stack(out) if isinstance(out, tuple) else out
    (out.float() * torch.linspace(-1, 1, out.numel()).reshape(out.shape)).sum().backward()
    grads = [t.grad for t in (*inputs, *module.parameters()) if t.grad is not None]
    return launched, out.detach(), grads


def _module_cases(dtype: torch.dtype) -> dict:
    """Name -> (module, call, inputs): an upstream module or the toolkit's forward patched on it, and its inputs."""
    family.apply_inkling2_patches()
    torch.manual_seed(0)
    config = tiny_inkling2_loop_config().text_config
    hidden = config.hidden_size
    clip_input = (torch.randn(2, 5, 3, 8) * torch.tensor([0.1, 1.0, 10.0]).view(1, 1, 3, 1)).to(dtype)
    positions = torch.arange(5).view(1, 5) * 300
    plain = loop_modeling.Inkling2LoopL2Clip(4.0)
    scaled = loop_modeling.Inkling2LoopScaledL2Clip(3, 8, 4.0)
    log_scaled = loop_modeling.Inkling2LoopLogScaledL2Clip(config, 3, 8, 4.0)
    read = loop_modeling.Inkling2LoopBlockAttentionResidual(config)
    message_read = loop_modeling.Inkling2LoopMessageAttentionResidual(config)
    gate = loop_modeling.Inkling2LoopMessageGate(config)
    for module in (scaled, log_scaled, read, message_read, gate):
        for parameter in module.parameters():
            parameter.data.normal_(1.0 if "scale" in module.__class__.__name__.lower() else 0.0, 0.5)
    blocks, partial = torch.randn(2, 3, 4, hidden).to(dtype), torch.randn(2, 3, hidden).to(dtype)
    cases = {
        "clip": (plain, plain, [clip_input]),
        "scaled_clip": (scaled, scaled, [clip_input]),
        "log_scaled_clip": (log_scaled, lambda x: log_scaled(x, positions), [clip_input]),
        "read": (
            read,
            lambda *x: family._block_attention_residual_forward(read, *x),
            [blocks, partial],
        ),
        "message_read": (
            message_read,
            lambda *x: family._message_attention_residual_forward(message_read, *x, 1),
            [blocks, partial],
        ),
        "gate": (
            gate,
            lambda *x: family._message_gate_forward(gate, *x),
            [partial, partial.flip(0)],
        ),
    }
    width, kernel = 16, loop_modeling.Inkling2LoopTextConfig().conv_kernel_size
    for dynamic in (False, True):
        for packed in (False, True):
            if dynamic:
                conv = loop_modeling.Inkling2LoopDynamicShortConvolution(width, 24, 2, kernel, 0, 0)
                conv.static_weight.data.normal_()
                conv.weight_proj.to(dtype)
            else:
                conv = loop_modeling.Inkling2LoopShortConvolution(width, kernel, 0, 0)
            conv.document_positions = torch.arange(23).remainder(7).view(1, 23) if packed else None
            inputs = [torch.randn(1, 23, width).to(dtype)] + [torch.randn(1, 23, 24).to(dtype)] * dynamic
            cases[f"conv_{'dynamic' if dynamic else 'static'}_{'packed' if packed else 'single'}"] = (
                    conv,
                conv,
                inputs,
            )
    return cases


def module_findings(dtype_name: str) -> list[str]:
    """In the interpreter: each patched module and kernel against its upstream form, outputs and the gradients of the
    inputs and parameters, the kernels launched with the switch on and none with it off."""
    dtype, found = getattr(torch, dtype_name), []
    rtol, atol_fraction = _TOLERANCE[dtype]
    for name, (module, call, inputs) in _module_cases(dtype).items():
        want_launched, *want = _flag_run("0", call, inputs, module)
        got_launched, *got = _flag_run("1", call, inputs, module)
        if want_launched or not got_launched:
            found.append(f"{name}: launches {dict(want_launched)} with the switch off, {dict(got_launched)} on")
        if len(got[1]) != len(want[1]) or not all(
            _close(a, b, rtol, atol_fraction) for a, b in zip([got[0], *got[1]], [want[0], *want[1]], strict=False)
        ):
            found.append(f"{name} {dtype_name}: outputs or gradients differ")
    return found


def swiglu_findings(dtype_name: str) -> list[str]:
    """In the interpreter: the kernels against the eager activation over contiguous rows, views into a fused projection,
    a ragged shape, an empty batch and every pairing of the extreme values, at the default and at other caps."""
    dtype, found = getattr(torch, dtype_name), []
    rtol, atol_fraction = _TOLERANCE[dtype]
    rtol, atol_fraction = (1e-5, 1e-5) if dtype == torch.float32 else (rtol, atol_fraction)
    extremes = torch.tensor(_EXTREMES)
    generator = torch.Generator().manual_seed(0)
    packed = (torch.randn(6, 192, generator=generator) * 6).to(dtype)
    cases = {
        "extremes": (
            extremes.repeat_interleave(13).reshape(13, 13).to(dtype),
            extremes.repeat(13).reshape(13, 13).to(dtype),
        ),
        "ragged": tuple((torch.randn(7, 1152, generator=generator) * 6).to(dtype) for _ in range(2)),
        "three_dim": tuple((torch.randn(3, 5, 130, generator=generator) * 30).to(dtype) for _ in range(2)),
        "empty": tuple(torch.zeros(0, 64, dtype=dtype) for _ in range(2)),
        "packed_views": tuple(packed.chunk(2, dim=-1)),
    }
    for caps in ((4.0, 25.0), (1.5, 3.0)):
        eager = loop_modeling.Inkling2LoopSoftcappedSwiGLU(
            SimpleNamespace(mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1])
        )
        for name, inputs in cases.items():
            want_in, got_in = ([t.detach().clone().requires_grad_() for t in inputs] for _ in range(2))
            want, got = eager(*want_in), softcapped_swiglu(*got_in, *caps)
            weight = torch.linspace(-1, 1, want.numel()).reshape(want.shape)
            (want.float() * weight).sum().backward()
            (got.float() * weight).sum().backward()
            if (got.dtype, got_in[0].grad.dtype, got_in[1].grad.dtype) != (dtype,) * 3:
                found.append(f"{name} {caps}: dtypes {got.dtype} {got_in[0].grad.dtype} {got_in[1].grad.dtype}")
            for label, a, b in (
                ("out", got, want),
                ("dgate", got_in[0].grad, want_in[0].grad),
                ("dup", got_in[1].grad, want_in[1].grad),
            ):
                if not _close(a, b, rtol, atol_fraction):
                    found.append(f"{name} {dtype_name} {caps} {label}")
    return found


def _loss_and_grads(value: str, lora: bool, seq: int):
    os.environ[FLAG] = value
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    assert TINY_INKLING2_LOOP_TEXT["loop_num_passes"] == 3
    excite_messages(model)
    if lora:
        model = get_peft_model(
            model, LoraConfig(r=4, lora_alpha=8, target_modules=r".*self_attn\.(q|k|v|o)_proj\.linear")
        )
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.randint(0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, seq), generator=torch.Generator().manual_seed(1))
    with _launches() as launched:
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
    return launched, loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def model_findings(lora: str) -> list[str]:
    """In the interpreter: a tiny Inkling-2-Mini trained a step with the switch off and on, with LoRA or not; every kernel
    must have run on, none off, and loss and gradients agree."""
    family.apply_inkling2_patches()
    use_lora, seq, found = lora == "lora", 17 if lora == "lora" else 24, []
    (ran_off, want_loss, want), (ran_on, got_loss, got) = (_loss_and_grads(value, use_lora, seq) for value in "01")
    if any(ran_off.get(name) for name in KERNEL_MODULES) or not all(ran_on.get(name) for name in KERNEL_MODULES):
        found.append(f"kernel launches {dict(ran_off)} with the switch off, {dict(ran_on)} on")
    if not want or got.keys() != want.keys():
        return [*found, "gradient sets differ"]
    if not _close(got_loss, want_loss, 1e-5, 0.0):
        found.append(f"loss {got_loss.item()} vs {want_loss.item()}")
    return found + [f"grad {n}" for n in want if not _close(got[n], want[n], *_MODEL_TOLERANCE)]


def _findings(check: str, arg: str) -> list[str]:
    return probe_findings(_PROBE.format(check=check, args=repr(arg)), _MARKER)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("check", ["module_findings", "swiglu_findings"])
def test_the_kernels_match_the_upstream_code(check, dtype_name):
    assert _findings(check, dtype_name) == []


@pytest.mark.parametrize("lora", ["full", "lora"])
def test_a_model_trains_the_same_with_the_switch_on(lora):
    assert _findings("model_findings", lora) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
