"""``HALO_INKLING2_LEAN_COPIES``: with it on, the copies in front of Inkling-2-Mini's gate and clip kernels are gone and
every output and gradient equals, bit for bit, what it is with it off. Each probe runs in the Triton interpreter in a
fresh process (``TRITON_INTERPRET`` is read at kernel definition), the switch off first, then on."""

import os

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels.fused_flag import uses_lean_copies, uses_lean_value_norm
from halo.models.families import inkling2 as family
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.repo import probe_findings

SWITCH = "HALO_INKLING2_LEAN_COPIES"
FUSED = "HALO_INKLING2_FUSED"
_MARKER = "LEAN_COPY_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_lean_copies import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""


@pytest.mark.parametrize(
    ("name", "reader"), [(SWITCH, uses_lean_copies), ("HALO_INKLING2_LEAN_VALUE_NORM", uses_lean_value_norm)]
)
def test_the_switch_is_on_by_default_and_turns_off(monkeypatch, name, reader):
    monkeypatch.delenv(name, raising=False)
    assert reader()
    for off in ("0", "off", "false"):
        monkeypatch.setenv(name, off)
        assert not reader()
    monkeypatch.setenv(name, "1")
    assert reader()


def _run(switch: str, call, inputs, module=None):
    """``(output, gradients of the inputs and the module's parameters)`` of ``call`` with the switch at ``switch``."""
    os.environ[SWITCH] = switch
    os.environ[FUSED] = "1"
    inputs = [t.detach().clone().requires_grad_() for t in inputs]
    if module is not None:
        module.zero_grad(set_to_none=True)
    out = call(*inputs)
    weights = torch.linspace(-1, 1, out.numel(), device=out.device).reshape(out.shape)
    (out.float() * weights).sum().backward()
    parameters = [] if module is None else list(module.parameters())
    return out.detach(), [t.grad for t in (*inputs, *parameters)]


def _same(label: str, off, on) -> list[str]:
    """Findings where the two runs' outputs or gradients are not equal bit for bit, or differ in dtype or layout."""
    found = []
    if not torch.equal(off[0], on[0]) or off[0].dtype != on[0].dtype:
        found.append(f"{label}: outputs differ")
    if len(off[1]) != len(on[1]):
        return [*found, f"{label}: {len(off[1])} gradients off, {len(on[1])} on"]
    for index, (a, b) in enumerate(zip(off[1], on[1], strict=True)):
        if a is None or b is None or a.dtype != b.dtype or not torch.equal(a, b):
            found.append(f"{label}: gradient {index} differs")
    return found


def _messages(dtype: torch.dtype, hidden: int):
    """A hidden state and one slice of a four-message stack (rows that are not adjacent), as the looped layers pass them."""
    torch.manual_seed(0)
    states = torch.randn(2, 5, hidden).to(dtype)
    stack = torch.randn(2, 5, 4, hidden).to(dtype)
    return states, stack


def gate_findings(dtype_name: str) -> list[str]:
    """The message gate (its kernels and the casts around its projections) on a strided message, as a stack slice and as
    a full-attention layer's slice of three states, at the run dtype and with the upstream fp32 gate weights."""
    dtype, found = getattr(torch, dtype_name), []
    family.apply_inkling2_patches()
    config = tiny_inkling2_loop_config().text_config
    states, stack = _messages(torch.float32, config.hidden_size)
    wide = torch.randn(2, 5, 3, config.hidden_size)
    for weights in ("run_dtype", "upstream"):
        gate = loop_modeling.Inkling2LoopMessageGate(config)
        for parameter in gate.parameters():
            parameter.data.normal_(0.0, 0.5)
        if weights == "run_dtype":
            gate.to(dtype)
        else:
            gate.down_proj.to(dtype)
        for name, hidden, message in (
            ("message_slice", states, stack[:, :, 1]),
            ("states_slice", wide[:, :, 0], stack[:, :, 2]),
        ):
            full = (hidden, message)
            call = lambda h, m, gate=gate: family._message_gate_forward(gate, h, m)  # noqa: E731
            off = _run("0", call, full, gate)
            on = _run("1", call, full, gate)
            found += _same(f"gate {name} {weights} {dtype_name}", off, on)
    return found


def _run_clip(switch: str, call, inputs, module):
    os.environ[SWITCH] = os.environ["HALO_INKLING2_LEAN_VALUE_NORM"] = switch
    os.environ[FUSED] = "1"
    inputs = [t.detach().clone().requires_grad_() for t in inputs]
    module.zero_grad(set_to_none=True)
    out = call(*inputs)
    heads_first = out.transpose(1, 2)  # as attention takes it; its gradient reaches the clip transposed, so strided
    weights = torch.linspace(-1, 1, out.numel(), device=out.device).reshape(heads_first.shape)
    (heads_first.float() * weights).sum().backward()
    return out.detach(), [t.grad for t in (*inputs, *module.parameters())], heads_first.is_contiguous()


def clip_findings(dtype_name: str) -> list[str]:
    """The L2 clips (plain, scaled, log-scaled) on a gradient that arrives transposed: equal outputs and gradients with
    the switch on, whose output viewed as ``[B, H, L, D]`` is contiguous, which off it is not."""
    dtype, found = getattr(torch, dtype_name), []
    family.apply_inkling2_patches()
    config = tiny_inkling2_loop_config().text_config
    torch.manual_seed(0)
    x = (torch.randn(2, 5, 3, 8) * torch.tensor([0.1, 1.0, 10.0]).view(1, 1, 3, 1)).to(dtype)
    positions = torch.arange(5).view(1, 5) * 300
    scaled = loop_modeling.Inkling2LoopScaledL2Clip(3, 8, 4.0)
    log_scaled = loop_modeling.Inkling2LoopLogScaledL2Clip(config, 3, 8, 4.0)
    for module in (scaled, log_scaled):
        for parameter in module.parameters():
            parameter.data.normal_(1.0, 0.5)
    cases = {
        "clip": (loop_modeling.Inkling2LoopL2Clip(4.0), lambda t: family._l2_clip(t, 4.0)),
        "scaled": (scaled, lambda t: scaled(t)),
        "log_scaled": (log_scaled, lambda t: log_scaled(t, positions)),
    }
    for name, (module, call) in cases.items():
        *off, off_contiguous = _run_clip("0", call, [x], module)
        *on, on_contiguous = _run_clip("1", call, [x], module)
        found += _same(f"{name} {dtype_name}", off, on)
        if off_contiguous or not on_contiguous:
            found.append(f"{name}: heads-first view contiguous {off_contiguous} off, {on_contiguous} on")
    return found


def _findings(check: str, arg: str) -> list[str]:
    return probe_findings(_PROBE.format(check=check, args=repr(arg)), _MARKER)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_the_gate_with_the_switch_on_equals_it_off_exactly(dtype_name):
    assert _findings("gate_findings", dtype_name) == []


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_the_clips_with_the_switch_on_equal_it_off_exactly_and_spare_attention_a_copy(dtype_name):
    assert _findings("clip_findings", dtype_name) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the norm kernel runs on CUDA; off CUDA it is torch ops")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_value_norm_with_the_switch_on_equals_it_off_exactly(dtype):
    from halo.kernels.unweighted_rms_norm import unweighted_rms_norm  # noqa: PLC0415 - Triton may be missing

    torch.manual_seed(0)
    x = torch.randn(2, 5, 3, 128, device="cuda").to(dtype)
    module = torch.nn.Identity()
    runs = [_run_clip(switch, lambda t: unweighted_rms_norm(t, 1e-6, t.dtype), [x], module) for switch in ("0", "1")]
    assert _same("value_norm", runs[0][:2], runs[1][:2]) == []
    assert not runs[0][2] and runs[1][2]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
