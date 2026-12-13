"""``HALO_FUSED_LAYER_TAIL``: the fused convolution-and-sum equals ``short_conv`` then ``residual_sum`` (or the cast) in
values and in every gradient, bit for bit (Triton's interpreter, in a fresh process), and the tiny looped model's layers
give the same logits and gradients with the switch on as off, in bf16 and fp32, with the sums' kernels no longer run."""

import os

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.kernels.inkling2_layer_tail import conv_residual_sum
from halo.kernels.inkling2_residual_sum import residual_sum
from halo.kernels.short_conv import short_conv
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_lean_residual import uses_fused_layer_tail
from tests.common.inkling2 import excite_messages
from tests.common.relative_attention_reference import launches
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SWITCH = "HALO_FUSED_LAYER_TAIL"
_MARKER = "FUSED_LAYER_TAIL_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_fused_layer_tail import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""
_SMALL_MODEL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}


def test_the_switch_is_on_by_default(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert uses_fused_layer_tail()
    monkeypatch.setenv(SWITCH, "0")
    assert not uses_fused_layer_tail()


def _same(label: str, off, on) -> list[str]:
    found = []
    if off[0].dtype != on[0].dtype or not torch.equal(off[0], on[0]):
        found.append(f"{label}: outputs differ")
    for index, (a, b) in enumerate(zip(off[1], on[1], strict=True)):
        if (a is None) != (b is None) or (a is not None and (a.dtype != b.dtype or not torch.equal(a, b))):
            found.append(f"{label}: gradient {index} differs")
    return found


def kernel_findings() -> list[str]:
    """The fused kernel against ``short_conv`` + ``residual_sum`` (or ``.to``) over the three uses (the layer's exit: fp32
    residual and bf16 convolution input to bf16; the tail's entry: bf16 block residual to fp32; a block boundary: no
    residual to fp32), with and without packed documents, a width off the block and each gradient needed or not."""
    found = []
    torch.manual_seed(0)
    k = 4
    for label, x_dtype, res_dtype, out_dtype in (
        ("exit", torch.bfloat16, torch.float32, torch.bfloat16),
        ("entry", torch.bfloat16, torch.bfloat16, torch.float32),
        ("boundary", torch.bfloat16, None, torch.float32),
        ("fp32", torch.float32, torch.float32, torch.float32),
    ):
        for packed in (False, True):
            for taps_grad in (False, True):
                for res_grad in (False, True):
                    if res_dtype is None and res_grad:
                        continue
                    x = (torch.randn(2 if not packed else 1, 37, 33) * 3).to(x_dtype)
                    taps = torch.randn(k, 33)
                    res = None if res_dtype is None else (torch.randn(x.shape) * 3).to(res_dtype)
                    positions = torch.cat([torch.arange(20), torch.arange(17)]) if packed else None
                    weights = torch.randn(x.shape)
                    runs = []
                    for fused in (False, True):
                        xs = x.detach().requires_grad_()
                        ts = taps.detach().requires_grad_(taps_grad)
                        rs = None if res is None else res.detach().requires_grad_(res_grad)
                        if fused:
                            out = conv_residual_sum(xs, ts, 2.0, rs, out_dtype, positions)
                        else:
                            conv = short_conv(xs, ts, 2.0, positions=positions)
                            out = conv.to(out_dtype) if rs is None else residual_sum(rs, conv, out_dtype)
                        (out.float() * weights).sum().backward()
                        runs.append((out.detach(), [xs.grad, ts.grad, None if rs is None else rs.grad]))
                    name = f"{label} packed={packed} taps_grad={taps_grad} res_grad={res_grad}"
                    found += _same(name, *runs)
    return found


def model_findings(dtype_name: str) -> list[str]:
    """The tiny looped model (every decoder-layer class, block boundaries and inner layers, three loop passes with
    messages) with LoRA, reentrant checkpointing and a packed row, every fused kernel on: logits and gradients with the
    switch off and on, and fewer residual-sum launches on."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=_SMALL_MODEL)
    excite_messages(model)
    target = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    model.to(getattr(torch, dtype_name))
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.config._attn_implementation = "eager"
    os.environ["HALO_INKLING2_FUSED"] = "1"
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
    found = _same(f"model {dtype_name}", off, on)
    if not off[1]:
        found.append("no gradients")
    if not ran_on.get("inkling2_residual_sum", 0) < ran_off.get("inkling2_residual_sum", 0):
        found.append(
            f"residual-sum launches: {ran_off.get('inkling2_residual_sum')} off, {ran_on.get('inkling2_residual_sum')} on"
        )
    return found


def test_the_fused_conv_sum_matches_the_two_kernels():
    assert probe_findings(_PROBE.format(check="kernel_findings", args=""), _MARKER) == []


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
def test_layers_with_the_fused_tail_match_without(dtype_name):
    probe = _PROBE.format(check="model_findings", args=f"{dtype_name!r}")
    assert probe_findings(probe, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
