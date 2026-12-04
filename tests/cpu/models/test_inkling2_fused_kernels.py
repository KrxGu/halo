"""Inkling 2's fused Triton kernels and their switches: each on by default with CUDA and off under ``0``, the upstream
code on a CPU tensor outside Triton's interpreter, and, under the interpreter in a fresh process (``TRITON_INTERPRET`` is
read at kernel definition), every kernel against the upstream code it replaces in outputs and gradients, and a tiny
Inkling-2-Mini's loss and gradients with each switch on against off, under reentrant checkpointing, three passes of the
looped layers, and LoRA."""

import os
import pathlib
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from triton.runtime.interpreter import InterpretedFunction

from halo.kernels.fused_flag import fused_flag
from halo.kernels.softcapped_swiglu import softcapped_swiglu
from halo.models.families import inkling2 as family
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_TEXT,
    excite_messages,
    tiny_inkling2_loop_config,
)
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Each switch and the kernel module it runs.
KERNEL_MODULES = {
    "HALO_INKLING2_FUSED_NORM": "unweighted_rms_norm",
    "HALO_INKLING2_FUSED_SWIGLU": "softcapped_swiglu",
    "HALO_INKLING2_FUSED_CLIP": "l2_clip",
    "HALO_INKLING2_FUSED_CONV": "short_conv",
    "HALO_INKLING2_FUSED_READ": "inkling2_residual_read",
    "HALO_INKLING2_FUSED_GATE": "inkling2_message_gate",
}
FUSED_FLAGS = (*KERNEL_MODULES, "HALO_INKLING2_TRITON_ATTN")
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
# A model's gradients: rtol and atol fraction. Fused convolution adds its taps in another order than eager's, and the
# fused SwiGLU's fp32 tanh differs from eager's in the last bits.
_MODEL_TOLERANCE = {"HALO_INKLING2_FUSED_CONV": (1e-4, 1e-5), "HALO_INKLING2_FUSED_SWIGLU": (1e-3, 1e-4)}


class _KernelRan(Exception):
    pass


def _stub(*args, **kwargs):
    raise _KernelRan


def _cuda(monkeypatch, present: bool):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: present)


def test_every_fused_kernel_is_on_by_default_with_cuda_and_zero_turns_it_off(monkeypatch):
    for name in FUSED_FLAGS:
        monkeypatch.delenv(name, raising=False)
    _cuda(monkeypatch, False)
    assert not any(fused_flag(name) for name in FUSED_FLAGS)
    _cuda(monkeypatch, True)
    assert all(fused_flag(name) for name in FUSED_FLAGS)
    for name in FUSED_FLAGS:
        monkeypatch.setenv(name, "0")
        assert not fused_flag(name)
        monkeypatch.setenv(name, "1")
        assert fused_flag(name)


def test_no_fused_flag_is_read_past_the_default():
    for path in pathlib.Path(family.__file__).parents[2].rglob("*.py"):
        text = path.read_text()
        for name in FUSED_FLAGS:
            assert f'env_flag("{name}"' not in text, f"{path} reads {name} without the CUDA default"


def test_a_cpu_tensor_runs_the_upstream_code_outside_the_interpreter(monkeypatch):
    for name in FUSED_FLAGS:
        monkeypatch.setenv(name, "1")
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert not any(fused_flag(name, torch.zeros(1)) for name in FUSED_FLAGS)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert all(fused_flag(name, torch.zeros(1)) for name in FUSED_FLAGS)
    family.apply_inkling2_patches()
    monkeypatch.delenv("TRITON_INTERPRET")
    act = loop_modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
    gate, up = torch.randn(4, 8), torch.randn(4, 8)
    want = (act.gate_softcap(gate) * torch.sigmoid(gate) * act.up_softcap(up)).to(gate.dtype)
    assert torch.equal(act.forward(gate, up), want)


@pytest.mark.parametrize("env", [None, "0"])
def test_the_read_and_the_gate_run_their_kernels_by_default_and_not_under_zero(monkeypatch, env):
    for name in FUSED_FLAGS:
        monkeypatch.delenv(name, raising=False) if env is None else monkeypatch.setenv(name, env)
    _cuda(monkeypatch, True)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    for name in ("AttentionResidualRead", "GateInput"):
        monkeypatch.setattr(family, name, SimpleNamespace(apply=_stub))
    config = tiny_inkling2_loop_config().text_config
    read = loop_modeling.Inkling2LoopBlockAttentionResidual(config)
    gate = loop_modeling.Inkling2LoopMessageGate(config)
    blocks, partial = torch.randn(1, 3, 2, config.hidden_size), torch.randn(1, 3, config.hidden_size)
    for call in (
        lambda: family._block_attention_residual_forward(read, blocks, partial),
        lambda: family._message_gate_forward(gate, partial, partial),
    ):
        if env is None:
            with pytest.raises(_KernelRan):
                call()
        else:
            call()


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


def _flag_run(flag: str, value: str, call, inputs, module):
    """``(kernels launched, output, gradients of the inputs and the module's parameters)`` of ``call`` with ``flag`` at
    ``value``."""
    os.environ[flag] = value
    inputs = [t.detach().clone().requires_grad_() for t in inputs]
    module.zero_grad(set_to_none=True)
    with _launches() as launched:
        out = call(*inputs)
    out = torch.stack(out) if isinstance(out, tuple) else out
    (out.float() * torch.linspace(-1, 1, out.numel()).reshape(out.shape)).sum().backward()
    grads = [t.grad for t in (*inputs, *module.parameters()) if t.grad is not None]
    return launched, out.detach(), grads


def _module_cases(dtype: torch.dtype) -> dict:
    """Name -> (flag, module, call, inputs): an upstream module or the toolkit's forward patched on it, and its inputs."""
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
    norm = loop_modeling.Inkling2LoopUnweightedRMSNorm()
    clip_flag, norm_flag = "HALO_INKLING2_FUSED_CLIP", "HALO_INKLING2_FUSED_NORM"
    cases = {
        "clip": (clip_flag, plain, plain, [clip_input]),
        "scaled_clip": (clip_flag, scaled, scaled, [clip_input]),
        "log_scaled_clip": (clip_flag, log_scaled, lambda x: log_scaled(x, positions), [clip_input]),
        "value_norm": (clip_flag, norm, norm, [clip_input]),
        "norm": (norm_flag, norm, lambda x: family._fp32_norm(norm, x), [torch.randn(4, 3, 64).to(dtype)]),
        "read": (
            "HALO_INKLING2_FUSED_READ",
            read,
            lambda *x: family._block_attention_residual_forward(read, *x),
            [blocks, partial],
        ),
        "message_read": (
            "HALO_INKLING2_FUSED_READ",
            message_read,
            lambda *x: family._message_attention_residual_forward(message_read, *x, 1),
            [blocks, partial],
        ),
        "gate": (
            "HALO_INKLING2_FUSED_GATE",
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
                "HALO_INKLING2_FUSED_CONV",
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
    for name, (flag, module, call, inputs) in _module_cases(dtype).items():
        want_launched, *want = _flag_run(flag, "0", call, inputs, module)
        got_launched, *got = _flag_run(flag, "1", call, inputs, module)
        if want_launched or KERNEL_MODULES[flag] not in got_launched:
            found.append(f"{name}: kernels launched {dict(want_launched)} with the switch off, {dict(got_launched)} on")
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


def _loss_and_grads(knob: str, value: str, lora: bool, seq: int):
    for name in FUSED_FLAGS:
        os.environ[name] = value if name == knob else "0"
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


def model_findings(knob: str) -> list[str]:
    """In the interpreter: a tiny Inkling-2-Mini trained a step with ``knob`` off and on, with and without LoRA, at a
    length on a tile edge and off it; its kernels must have run, and loss and gradients agree."""
    family.apply_inkling2_patches()
    rtol, atol_fraction = _MODEL_TOLERANCE.get(knob, (1e-4, 0.0))
    found = []
    for lora in (False, True):
        for seq in (24, 17):
            case = f"lora={lora} seq={seq}"
            (ran_off, want_loss, want), (ran_on, got_loss, got) = (
                _loss_and_grads(knob, value, lora, seq) for value in ("0", "1")
            )
            if ran_off.get(KERNEL_MODULES[knob]) or not ran_on.get(KERNEL_MODULES[knob]):
                found.append(f"{case}: kernel launches {dict(ran_off)} with the switch off, {dict(ran_on)} on")
            if not want or got.keys() != want.keys():
                found.append(f"{case}: gradient sets differ")
                continue
            if not _close(got_loss, want_loss, 1e-5, 0.0):
                found.append(f"{case}: loss {got_loss.item()} vs {want_loss.item()}")
            found += [f"{case}: grad {n}" for n in want if not _close(got[n], want[n], rtol, atol_fraction)]
    return found


def _findings(check: str, arg: str) -> list[str]:
    return probe_findings(_PROBE.format(check=check, args=repr(arg)), _MARKER)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("check", ["module_findings", "swiglu_findings"])
def test_the_kernels_match_the_upstream_code(check, dtype_name):
    assert _findings(check, dtype_name) == []


@pytest.mark.parametrize("knob", KERNEL_MODULES)
def test_a_model_trains_the_same_with_the_flag_on(knob):
    assert _findings("model_findings", knob) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
