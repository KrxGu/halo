"""``HALO_LEAN_RESIDUAL``: the residual-sum kernel equals ``(a.float() + b.float()).to(dtype)`` in values, layout and
gradients (Triton's interpreter, in a fresh process: ``TRITON_INTERPRET`` is read at kernel definition), and the tiny
looped model's lean decoder layers give upstream's logits and gradients bit for bit, in bf16 and fp32, kernel or eager."""

import os

import pytest
import torch
from peft import LoraConfig, get_peft_model

import halo.models.families.inkling2_lean_residual as lean_residual

from halo.kernels.inkling2_residual_sum import residual_sum
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_lean_residual import uses_lean_residual
from tests.common.inkling2 import excite_messages
from tests.common.relative_attention_reference import launches
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SWITCH = "HALO_LEAN_RESIDUAL"
_MARKER = "LEAN_RESIDUAL_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_lean_residual import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""
_SMALL_MODEL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}


def test_the_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert uses_lean_residual()
    monkeypatch.setenv(SWITCH, "0")
    assert not uses_lean_residual()


def _same(label: str, off, on) -> list[str]:
    found = []
    if off[0].dtype != on[0].dtype or not torch.equal(off[0], on[0]):
        found.append(f"{label}: outputs differ")
    for index, (a, b) in enumerate(zip(off[1], on[1], strict=True)):
        if a is None or b is None or a.dtype != b.dtype or not torch.equal(a, b):
            found.append(f"{label}: gradient {index} differs")
    return found


def sum_findings() -> list[str]:
    """The kernel against ``(a.float() + b.float()).to(dtype)`` over the operand and result dtypes the layers use and
    over layouts (contiguous, both transposed, one transposed): values, layout and gradients."""
    found = []
    torch.manual_seed(0)
    layouts = {
        "contiguous": (lambda t: t, lambda t: t),
        "transposed": (lambda t: t.transpose(1, 2).contiguous().transpose(1, 2),) * 2,
        "mixed": (lambda t: t, lambda t: t.transpose(1, 2).contiguous().transpose(1, 2)),
    }
    launched_total = 0
    for a_dtype, b_dtype, dtype in (
        (torch.bfloat16, torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32, torch.float32),
        (torch.float16, torch.float32, torch.float16),
    ):
        for layout, (lay_a, lay_b) in layouts.items():
            a, b = lay_a(torch.randn(3, 7, 33).to(a_dtype)), lay_b(torch.randn(3, 7, 33).to(b_dtype))
            weights = torch.randn(3, 7, 33)
            runs = []
            for fused in (False, True):
                x, y = a.detach().requires_grad_(), b.detach().requires_grad_()
                with launches() as launched:
                    out = residual_sum(x, y, dtype) if fused else (x.float() + y.float()).to(dtype)
                launched_total += launched.get("inkling2_residual_sum", 0)
                (out.float() * weights).sum().backward()
                runs.append((out.detach(), [x.grad, y.grad], out.stride()))
            label = f"sum {a_dtype} + {b_dtype} -> {dtype}, {layout}"
            found += _same(label, runs[0][:2], runs[1][:2])
            if runs[0][2] != runs[1][2]:
                found.append(f"{label}: layout {runs[1][2]}, eager {runs[0][2]}")
    if launched_total != 8:  # the contiguous and transposed pairs; a mixed pair takes the eager expression
        found.append(f"{launched_total} kernel launches, 8 expected")
    return found


def model_findings(dtype_name: str, kernel: str) -> list[str]:
    """The tiny looped model (every decoder-layer class, block boundaries and inner layers, three loop passes with
    messages) with LoRA, reentrant checkpointing and a packed row: logits and gradients with the switch off and on."""
    apply_inkling2_patches()
    if kernel == "1":  # the sum's kernel alone: the other fused kernels stay eager, the same in both runs
        lean_residual.fused_flag = lambda *tensors: True
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=_SMALL_MODEL)
    excite_messages(model)
    target = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    model.to(getattr(torch, dtype_name))
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.config._attn_implementation = "eager"
    os.environ["HALO_INKLING2_FUSED"] = "0"
    documents = (20, 33, 11)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    ids = torch.randint(3, 500, (1, sum(documents)), generator=torch.Generator().manual_seed(1))

    def run(switch: str):
        os.environ[SWITCH] = switch
        model.zero_grad(set_to_none=True)
        with launches() as launched:
            logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
            logits.float().square().mean(-1).sum().backward()
        grads = [p.grad.clone() for _, p in sorted(model.named_parameters()) if p.grad is not None]
        return launched, (logits.detach(), grads)

    ran_off, off = run("0")
    ran_on, on = run("1")
    found = _same(f"model {dtype_name} kernel {kernel}", off, on)
    if not off[1]:
        found.append("no gradients")
    sums = ran_on.get("inkling2_residual_sum", 0)
    if ran_off.get("inkling2_residual_sum") or (kernel == "1") != (sums > 0):
        found.append(f"residual-sum launches: {ran_off.get('inkling2_residual_sum')} off, {sums} on")
    return found


def test_the_fused_sum_matches_eager():
    assert probe_findings(_PROBE.format(check="sum_findings", args=""), _MARKER) == []


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
@pytest.mark.parametrize("kernel", ["1", "0"])
def test_lean_layers_match_upstream(dtype_name, kernel):
    probe = _PROBE.format(check="model_findings", args=f"{dtype_name!r}, {kernel!r}")
    assert probe_findings(probe, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
