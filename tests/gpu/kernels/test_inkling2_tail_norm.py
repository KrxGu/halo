"""``HALO_FUSED_LAYER_TAIL_NORM``: the tiny looped model, with LoRA on its attention and the layer tail's MLP message gate
fused with the norm and cast after it, gives the same logits and every gradient, bit for bit, as without it, with and
without reentrant checkpointing and the convolution-sum fusion."""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
_MODEL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4, "hidden_size": 2304}
_SWITCHES = ("HALO_FUSED_LAYER_TAIL_NORM", "HALO_FUSED_LAYER_TAIL", "HALO_FUSED_LAYER_FRONT")


def _run(checkpointed: bool, switches: dict[str, str]):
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
    calls = [0]
    real = front.GateNormCast.apply
    front.GateNormCast.apply = lambda *a: (calls.__setitem__(0, calls[0] + 1), real(*a))[1]

    def run(values: dict[str, str]):
        for name in _SWITCHES:
            os.environ[name] = values.get(name, "0")
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, position_ids=position_ids, use_cache=False).logits
        logits.float().square().mean(-1).sum().backward()
        grads = [p.grad.clone() for _, p in sorted(model.named_parameters()) if p.grad is not None]
        return logits.detach(), grads

    try:
        off = run({k: v for k, v in switches.items() if k != "HALO_FUSED_LAYER_TAIL_NORM"})
        calls[0] = 0
        on = run(switches)
    finally:
        front.GateNormCast.apply = real
        for name in _SWITCHES:
            os.environ.pop(name, None)
    return off, on, calls[0]


@pytest.mark.parametrize("checkpointed", [True, False])
@pytest.mark.parametrize("conv_sum", [False, True])
def test_the_looped_model_is_bit_equal_with_the_tail_norm_fused(checkpointed, conv_sum):
    switches = {"HALO_FUSED_LAYER_TAIL_NORM": "1", **({"HALO_FUSED_LAYER_TAIL": "1"} if conv_sum else {})}
    off, on, gate_calls = _run(checkpointed, switches)
    assert gate_calls, "the fused gate never ran"
    assert torch.equal(off[0], on[0])
    assert off[1] and len(off[1]) == len(on[1])
    assert [i for i, (a, b) in enumerate(zip(off[1], on[1], strict=True)) if not torch.equal(a, b)] == []
