"""``HALO_INKLING2_FUSED_NORM``: the unweighted RMS norm's autograd function (its torch form, which is what runs off
CUDA, shares its backward formula with the Triton kernel) against eager, and a tiny Inkling-2-Mini's loss and gradients
with the flag on against off, under reentrant checkpointing, three passes of the looped layers, and LoRA."""

import pathlib

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

import halo.models.families.inkling2 as inkling2_family
from halo.kernels.fused_flag import fused_flag
from halo.kernels.inkling2_message_gate import attention_gate, gate_input, gate_mix
from halo.kernels.inkling2_residual_read import attention_residual_read
from halo.kernels.l2_clip import l2_clip
from halo.kernels.unweighted_rms_norm import unweighted_rms_norm
from halo.models.families.inkling2 import _log_scale_tau, apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages, tiny_inkling2_loop_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOBS = (
    "HALO_INKLING2_FUSED_NORM",
    "HALO_INKLING2_FUSED_READ",
    "HALO_INKLING2_FUSED_GATE",
    "HALO_INKLING2_FUSED_CLIP",
    "HALO_INKLING2_FUSED_CONV",
)


FUSED_FLAGS = (
    "HALO_INKLING2_FUSED_NORM",
    "HALO_INKLING2_FUSED_SWIGLU",
    "HALO_INKLING2_FUSED_CLIP",
    "HALO_INKLING2_FUSED_CONV",
    "HALO_INKLING2_FUSED_READ",
    "HALO_INKLING2_FUSED_GATE",
    "HALO_INKLING2_TRITON_ATTN",
)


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
    for path in pathlib.Path(inkling2_family.__file__).parents[2].rglob("*.py"):
        text = path.read_text()
        for name in FUSED_FLAGS:
            assert f'env_flag("{name}"' not in text, f"{path} reads {name} without the CUDA default"


@pytest.mark.parametrize("env", [None, "0"])
def test_the_read_and_the_gate_run_their_kernels_by_default_and_not_under_zero(monkeypatch, env):
    for name in FUSED_FLAGS:
        monkeypatch.delenv(name, raising=False) if env is None else monkeypatch.setenv(name, env)
    _cuda(monkeypatch, True)
    calls = []
    for name in ("attention_residual_read", "gate_input", "gate_mix"):
        real = getattr(inkling2_family, name)
        monkeypatch.setattr(inkling2_family, name, lambda *a, _n=name, _r=real: (calls.append(_n), _r(*a))[1])
    config = tiny_inkling2_loop_config().text_config
    read = loop_modeling.Inkling2LoopBlockAttentionResidual(config)
    gate = loop_modeling.Inkling2LoopMessageGate(config)
    blocks, partial = torch.randn(1, 3, 2, config.hidden_size), torch.randn(1, 3, config.hidden_size)
    inkling2_family._block_attention_residual_forward(read, blocks, partial)
    inkling2_family._message_gate_forward(gate, partial, partial)
    assert calls == (["attention_residual_read", "gate_input", "gate_mix"] if env is None else [])


def test_the_function_passes_gradcheck_in_fp64():
    x = torch.randn(3, 2, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: unweighted_rms_norm(t, 1e-6, torch.float64), (x,))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_function_is_the_eager_norm_with_the_cast_folded_in(dtype):
    norm = loop_modeling.Inkling2LoopUnweightedRMSNorm()
    x = torch.randn(4, 3, 64, dtype=dtype, requires_grad=True)
    want = norm(x.float())
    (want * torch.arange(64.0)).sum().backward()
    want_grad, x.grad = x.grad.clone(), None
    got = unweighted_rms_norm(x, norm.eps, torch.float32)
    (got * torch.arange(64.0)).sum().backward()
    assert got.dtype == torch.float32 and x.grad.dtype == dtype
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x.grad, want_grad, rtol=1e-5 if dtype == torch.float32 else 1e-2, atol=1e-6)


def test_the_read_and_the_gate_pass_gradcheck_in_fp64():
    blocks, partial, query = (
        torch.randn(*s, dtype=torch.float64, requires_grad=True) for s in ((2, 3, 4, 8), (2, 3, 8), (4, 8))
    )
    assert torch.autograd.gradcheck(lambda *t: attention_residual_read(*t, 1e-6), (blocks, partial, query))
    h, m, f, g = (torch.randn(3, 8, dtype=torch.float64, requires_grad=True) for _ in range(4))
    assert torch.autograd.gradcheck(lambda *t: gate_input(*t, 1e-6, torch.float64), (h, m))
    assert torch.autograd.gradcheck(gate_mix, (h, m, f, g))
    assert torch.autograd.gradcheck(attention_gate, (h, m))


def test_l2_clip_passes_gradcheck_in_fp64_clipped_and_not():
    x = (
        torch.randn(2, 5, 3, 8, dtype=torch.float64) * torch.tensor([0.1, 1.0, 10.0]).view(1, 1, 3, 1)
    ).requires_grad_()
    scale = (torch.rand(3, 8, dtype=torch.float64) + 0.5).requires_grad_()
    tau = torch.rand(1, 5, dtype=torch.float64) + 0.5
    assert torch.autograd.gradcheck(lambda t, s: l2_clip(t, 4.0, s, tau), (x, scale))
    assert torch.autograd.gradcheck(lambda t: l2_clip(t, 4.0), (x,))


def test_l2_clip_is_the_log_scaled_eager_clip_in_bf16():
    clip = loop_modeling.Inkling2LoopLogScaledL2Clip(tiny_inkling2_loop_config().text_config, 3, 8, 4.0)
    clip.scale.data = torch.rand(3, 8) + 0.5
    positions = torch.arange(40).view(1, 40) * 300
    x = (torch.randn(1, 40, 3, 8) * 3).bfloat16().requires_grad_()
    weights = torch.randn(1, 40, 3, 8)
    want = clip(x, positions)
    (want.float() * weights).sum().backward()
    want_grad, want_scale, x.grad, clip.scale.grad = x.grad.clone(), clip.scale.grad.clone(), None, None
    tau = _log_scale_tau(clip.log_scale, positions)
    got = l2_clip(x, 4.0, clip.scale, tau)
    (got.float() * weights).sum().backward()
    torch.testing.assert_close(got.float(), want.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x.grad.float(), want_grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(clip.scale.grad, want_scale, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
def test_the_fused_convolution_is_the_eager_one_in_bf16(monkeypatch, dynamic, packed):
    apply_inkling2_patches()
    width, heads, kernel = 16, 2, loop_modeling.Inkling2LoopTextConfig().conv_kernel_size
    torch.manual_seed(0)
    if dynamic:
        conv = loop_modeling.Inkling2LoopDynamicShortConvolution(width, 24, heads, kernel, 0, 0)
        conv.static_weight.data.normal_()
        conv.weight_proj.bfloat16()
    else:
        conv = loop_modeling.Inkling2LoopShortConvolution(width, kernel, 0, 0)
    conv.document_positions = torch.arange(23).remainder(7).view(1, 23) if packed else None
    x = torch.randn(1, 23, width).bfloat16().requires_grad_()
    source = torch.randn(1, 23, 24).bfloat16().requires_grad_()
    weights = torch.randn(1, 23, width)
    results = []
    for flag in "01":
        monkeypatch.setenv("HALO_INKLING2_FUSED_CONV", flag)
        for t in (x, source, *conv.parameters()):
            t.grad = None
        out = conv(x, source) if dynamic else conv(x)
        (out.float() * weights).sum().backward()
        results.append(
            (out.detach(), x.grad.clone(), *[p.grad.clone() for p in conv.parameters() if p.grad is not None])
        )
    for want, got in zip(*results, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-2)
    assert len(results[0]) == len(results[1]) > 2


def _loss_and_grads(monkeypatch, knob: str | None, lora: bool, seq: int = 24):
    for name in KNOBS:
        monkeypatch.setenv(name, "1" if name == knob else "0")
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
    model(input_ids=ids, labels=ids).loss.backward()
    loss = model(input_ids=ids, labels=ids).loss.detach()
    return loss, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("seq", [24, 17])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("knob", KNOBS)
def test_a_model_trains_the_same_with_the_flag_on(monkeypatch, knob, lora, seq):
    apply_inkling2_patches()
    want_loss, want = _loss_and_grads(monkeypatch, None, lora, seq)
    got_loss, got = _loss_and_grads(monkeypatch, knob, lora, seq)
    assert want and got.keys() == want.keys()
    torch.testing.assert_close(got_loss, want_loss, rtol=1e-6, atol=1e-6)
    for name in want:
        # The fused convolution adds its taps in another order than eager's, so fp32 gradients differ by about 1e-6 of
        # a tensor's scale, which an absolute floor of 1e-7 flags on near-zero elements.
        atol = 1e-5 * want[name].abs().max().item() if knob == "HALO_INKLING2_FUSED_CONV" else 1e-7
        torch.testing.assert_close(got[name], want[name], rtol=1e-4, atol=atol, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
