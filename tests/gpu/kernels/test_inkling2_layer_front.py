"""``halo.kernels.inkling2_layer_front`` against the chain it replaces (gate mix, torch's ``F.rms_norm``, bf16 cast),
forward and every gradient, bit for bit, on the real width."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.inkling2_layer_front import gate_norm_cast, norm_cast
from halo.kernels.inkling2_message_gate import gate_mix

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
WIDTH, EPS = 2304, 1e-6


def _inputs(rows: int, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, scale=1.0: torch.randn(*s, device="cuda", generator=gen) * scale  # noqa: E731
    weight = (1 + 0.2 * r(WIDTH)).bfloat16()
    return (
        r(rows, WIDTH, scale=3),
        r(rows, WIDTH, scale=2),
        r(rows, WIDTH).bfloat16(),
        r(rows, WIDTH).bfloat16(),
        weight,
    )


def _reference_norm_cast(x, weight, dtype):
    return F.rms_norm(x, (WIDTH,), weight.float(), EPS).to(dtype)


@pytest.mark.parametrize("rows", [1, 7, 300])
def test_gate_norm_cast_equals_the_chain(rows):
    h, m, f, g, w = _inputs(rows)
    grad = torch.randn(rows, WIDTH, device="cuda").bfloat16()
    want_in = [t.clone().requires_grad_() for t in (h, m, f, g)]
    got_in = [t.clone().requires_grad_() for t in (h, m, f, g)]
    want = _reference_norm_cast(gate_mix(*want_in), w, torch.bfloat16)
    want.backward(grad)
    got = gate_norm_cast(*got_in, w, EPS, torch.bfloat16)
    got.backward(grad)
    assert torch.equal(got, want)
    for a, b in zip(got_in, want_in, strict=True):
        assert torch.equal(a.grad, b.grad)


@pytest.mark.parametrize("copies", [1, 3])
def test_norm_cast_equals_the_chain(copies):
    h, _, _, _, w = _inputs(300)
    grads = [torch.randn(300, WIDTH, device="cuda").bfloat16() for _ in range(copies)]
    want_x = h.clone().requires_grad_()
    normed = F.rms_norm(want_x, (WIDTH,), w.float(), EPS)
    outs = [normed.to(torch.bfloat16) for _ in range(copies)]
    # autograd runs the last cast's backward first, so the fp32 sum is (g_last + ...) + g_first
    for o, g in zip(reversed(outs), reversed(grads), strict=True):
        pass
    torch.autograd.backward(outs, grads)
    got_x = h.clone().requires_grad_()
    got = norm_cast(got_x, w, EPS, torch.bfloat16, copies)
    torch.autograd.backward(list(got), grads)
    for a, b in zip(got, outs, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(got_x.grad, want_x.grad)


_MODEL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4, "hidden_size": WIDTH}


def _model_run(checkpointed: bool):
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    import halo.kernels.inkling2_layer_front as front  # noqa: PLC0415 - GPU test only
    from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS  # noqa: PLC0415
    from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model  # noqa: PLC0415
    from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415
    from tests.common.inkling2 import excite_messages  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415

    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=_MODEL)
    excite_messages(model)
    spec = next(s for s in LIGER_FAMILY_SPECS if "inkling2_loop_text" in s.model_types)
    apply_fused_modules_to_model(model, spec, {"rms_norm": True})
    target = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    model.to(device="cuda", dtype=torch.bfloat16).train()
    if checkpointed:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.enable_input_require_grads()
    model.config._attn_implementation = "eager"
    documents = (200, 331, 111)
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0).cuda()
    ids = torch.randint(3, 500, (1, sum(documents)), generator=torch.Generator().manual_seed(1)).cuda()
    calls = {"gate": 0, "norm": 0}
    real_gate, real_norm = front.GateNormCast.apply, front.NormCast.apply
    front.GateNormCast.apply = lambda *a: (calls.__setitem__("gate", calls["gate"] + 1), real_gate(*a))[1]
    front.NormCast.apply = lambda *a: (calls.__setitem__("norm", calls["norm"] + 1), real_norm(*a))[1]

    def run(switch: str):
        import os  # noqa: PLC0415

        os.environ["HALO_FUSED_LAYER_FRONT"] = switch
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
        logits.float().square().mean(-1).sum().backward()
        grads = [p.grad.clone() for _, p in sorted(model.named_parameters()) if p.grad is not None]
        return logits.detach(), grads

    try:
        off, on = run("0"), run("1")
    finally:
        front.GateNormCast.apply, front.NormCast.apply = real_gate, real_norm
    return off, on, calls


@pytest.mark.parametrize("checkpointed", [True, False])
def test_the_looped_model_is_bit_equal_with_the_front_fused(checkpointed):
    off, on, calls = _model_run(checkpointed)
    assert calls["gate"] and calls["norm"], calls
    assert torch.equal(off[0], on[0])
    assert off[1] and len(off[1]) == len(on[1])
    assert [i for i, (a, b) in enumerate(zip(off[1], on[1], strict=True)) if not torch.equal(a, b)] == []
