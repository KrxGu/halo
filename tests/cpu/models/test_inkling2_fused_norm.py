"""``HALO_INKLING2_FUSED_NORM``: the unweighted RMS norm's autograd function (its torch form, which is what runs off
CUDA, shares its backward formula with the Triton kernel) against eager, and a tiny Inkling-2-Mini's loss and gradients
with the flag on against off, under reentrant checkpointing, three passes of the looped layers, and LoRA."""

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

from halo.kernels.unweighted_rms_norm import unweighted_rms_norm
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOBS = ("HALO_INKLING2_FUSED_NORM", "HALO_INKLING2_COMPILE_GLUE")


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
        torch.testing.assert_close(got[name], want[name], rtol=1e-4, atol=1e-7, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
