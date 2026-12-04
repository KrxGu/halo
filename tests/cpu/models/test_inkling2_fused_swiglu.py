"""``HALO_INKLING2_FUSED_SWIGLU``: the fused softcapped SwiGLU's kernels, under Triton's interpreter in a fresh process
(``TRITON_INTERPRET`` is read at kernel definition), against the upstream activation in outputs and in the gradients of
gate and up, at the dtypes the model runs; and a tiny Inkling-2-Mini's loss and gradients with the flag on against off,
under reentrant checkpointing and LoRA."""

import os
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

from halo.kernels.softcapped_swiglu import softcapped_swiglu
from halo.models.families import inkling2 as family
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_MARKER = "SWIGLU_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_inkling2_fused_swiglu import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""
# Both signs past the caps (4 and 25), the caps themselves, zero, and the saturated tails of sigmoid and tanh.
_EXTREMES = (-1e4, -100.0, -25.0, -4.0, -1.0, -1e-6, 0.0, 1e-6, 1.0, 4.0, 25.0, 100.0, 1e4)
# rtol, and atol as a fraction of the largest reference value: a bf16 rounding flip moves an entry by 2**-8.
_TOLERANCE = {torch.float32: (1e-5, 1e-5), torch.bfloat16: (1.6e-2, 1e-2)}


def kernel_findings(dtype_name: str) -> list[str]:
    """In the interpreter: the kernels against the eager activation over contiguous rows, views into a fused projection,
    a ragged shape, an empty batch and every pairing of the extreme values, at the default and at other caps."""
    dtype, found = getattr(torch, dtype_name), []
    rtol, atol_fraction = _TOLERANCE[dtype]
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
                a, b = a.float(), b.float()
                atol = atol_fraction * (b.abs().max().item() if b.numel() else 0.0)
                if not torch.isfinite(a).all() or not torch.allclose(a, b, rtol=rtol, atol=atol):
                    found.append(f"{name} {dtype_name} {caps} {label}: max diff {(a - b).abs().max().item()}")
    return found


def model_findings(lora: bool) -> list[str]:
    """In the interpreter: a tiny Inkling-2-Mini trained a step with the flag off and on, three loop passes under
    reentrant checkpointing, optionally with LoRA; the kernel must have run, and loss and gradients agree."""
    family.apply_inkling2_patches()
    calls = []
    real = family.softcapped_swiglu
    family.softcapped_swiglu = lambda *args: calls.append(1) or real(*args)

    def run(flag: str):
        os.environ["HALO_INKLING2_FUSED_SWIGLU"] = flag
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
        excite_messages(model)
        if lora:
            model = get_peft_model(
                model, LoraConfig(r=4, lora_alpha=8, target_modules=r".*self_attn\.(q|k|v|o)_proj\.linear")
            )
        model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        ids = torch.randint(
            0, TINY_INKLING2_LOOP_TEXT["vocab_size"], (1, 24), generator=torch.Generator().manual_seed(1)
        )
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    want_loss, want = run("0")
    ran_off = len(calls)
    got_loss, got = run("1")
    found = []
    if ran_off or not calls:
        found.append(f"kernel calls: {ran_off} with the flag off, {len(calls)} with it on")
    if not want or got.keys() != want.keys():
        found.append("gradient sets differ")
    elif not torch.allclose(got_loss, want_loss, rtol=1e-5, atol=1e-6):
        found.append(f"loss {got_loss.item()} vs {want_loss.item()}")
    for name in want.keys() & got.keys():
        if not torch.allclose(got[name], want[name], rtol=1e-3, atol=1e-6 + 1e-4 * want[name].abs().max().item()):
            found.append(f"grad {name}")
    return found


def _findings(check: str, args: str) -> list[str]:
    return probe_findings(_PROBE.format(check=check, args=args), _MARKER)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_the_kernels_match_the_upstream_activation(dtype_name):
    assert _findings("kernel_findings", repr(dtype_name)) == []


@pytest.mark.parametrize("lora", [False, True])
def test_a_tiny_model_trains_the_same_with_the_flag_on(lora):
    assert _findings("model_findings", repr(lora)) == []


def test_off_cuda_the_flag_leaves_the_upstream_activation(monkeypatch):
    family.apply_inkling2_patches()
    monkeypatch.setenv("HALO_INKLING2_FUSED_SWIGLU", "1")
    act = loop_modeling.Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0))
    gate, up = torch.randn(4, 8, dtype=torch.bfloat16), torch.randn(4, 8, dtype=torch.bfloat16)
    want = (act.gate_softcap(gate.float()) * torch.sigmoid(gate.float()) * act.up_softcap(up.float())).to(gate.dtype)
    assert torch.equal(act.forward(gate, up), want)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
