#!/usr/bin/env python
"""The layer-rewrite switches HALO_FUSED_LAYER_TAIL, HALO_FUSED_MOE_GLUE, HALO_FUSED_CE_HEAD, HALO_FUSED_LAYER_FRONT and HALO_FUSED_LAYER_TAIL_NORM, HALO_FAST_ATTN_LOGITS and HALO_ATTN_DQ_STAGES=1 together: the tiny looped
Inkling-2 on the GPU (bf16, LoRA, expert-parallel layers on one rank, reentrant checkpointing, a packed row) gives
torch.equal logits and gradients with all on as with all off, and with each alone."""

import os

import torch
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SWITCHES = (
    "HALO_FUSED_LAYER_TAIL",
    "HALO_FUSED_MOE_GLUE",
    "HALO_FUSED_CE_HEAD",
    "HALO_FUSED_LAYER_FRONT",
    "HALO_FUSED_LAYER_TAIL_NORM",
    "HALO_FAST_ATTN_LOGITS",
    "HALO_ATTN_DQ_STAGES",
    "HALO_ATTN_V2",
)
SMALL = {"num_hidden_layers": 6, "loop_layer_index_start": 2, "loop_layer_index_end": 4}


def _model():
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=SMALL)
    excite_messages(model)
    model = apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    target = r".*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear"
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=target, init_lora_weights=False))
    model = model.to("cuda", torch.bfloat16)
    model.train().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


def _run(model, ids, positions, on: tuple[str, ...] | None):
    """``on`` None: every switch unset, so the defaults (all on)."""
    for name in SWITCHES:
        if on is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = "1" if name in on else "0"
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=ids, position_ids=positions, use_cache=False).logits
    logits.float().square().mean(-1).sum().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


@gpu_test_main(exact_world_size=1, prefix="batch1_switches", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    model = _model()
    docs = (20, 33, 11)
    positions = torch.cat([torch.arange(n) for n in docs]).unsqueeze(0).cuda()
    ids = torch.randint(3, 500, (1, sum(docs)), generator=torch.Generator().manual_seed(1)).cuda()
    base = _run(model, ids, positions, ())
    assert base[1], "no gradients"

    calls = []
    real = compute.sort_permute
    compute.sort_permute = lambda *a, **k: (calls.append(1), real(*a, **k))[1]

    def same(on):
        calls.clear()
        got = _run(model, ids, positions, on)
        assert bool(calls) == (on is None or "HALO_FUSED_MOE_GLUE" in on), f"fused sort+permute ran {len(calls)} times"
        assert torch.equal(base[0], got[0]), "logits differ"
        assert got[1].keys() == base[1].keys()
        bad = [n for n in base[1] if not torch.equal(base[1][n], got[1][n])]
        assert not bad, f"gradients differ: {bad[:3]}"

    record_check(checks, "model_equal[defaults]", lambda: same(None))
    for combo in [(s,) for s in SWITCHES] + [SWITCHES]:
        record_check(
            checks, f"model_equal[{'+'.join(c.removeprefix('HALO_') for c in combo)}]", lambda c=combo: same(c)
        )

    return {"checks": checks}


if __name__ == "__main__":
    run()
