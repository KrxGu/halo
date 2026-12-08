#!/usr/bin/env python
"""``HALO_INKLING2_STACKS_IN_CKPT`` on a tiny Inkling-2-Mini in bf16 on the GPU, where the message read and gates run
the Triton kernels: the loss and every gradient are bit-equal to the plain path's with all layers checkpointed and with
looped layers unchecked, and the fully checkpointed step peaks lower by about the message stacks."""

import os

import torch

from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_message_stacks import SWITCH, apply_inkling2_message_stacks
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
TOKENS = 8192
# Two later passes over the four looped layers, each keeping an fp32 [tokens, 4, hidden] stack when the read is outside.
MESSAGE_BYTES = 8 * TOKENS * 4 * TINY_INKLING2_LOOP_TEXT["hidden_size"] * 4


def _step(env, enabled: bool, unchecked: tuple[int, ...]):
    env[SWITCH] = "1" if enabled else "0"
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, torch.bfloat16).train()
    excite_messages(model)
    model.model.message_input.query.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    for index, layer in enumerate(model.model.layers):
        layer.gradient_checkpointing = index not in unchecked
    ids = torch.randint(
        0,
        TINY_INKLING2_LOOP_TEXT["vocab_size"],
        (1, TOKENS),
        device=DEV,
        generator=torch.Generator(DEV).manual_seed(1),
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    del model
    torch.cuda.empty_cache()
    return loss.detach(), grads, peak


def check_bit_equal_and_lower_peak(env, unchecked: tuple[int, ...]) -> None:
    want_loss, want_grads, want_peak = _step(env, False, unchecked)
    loss, grads, peak = _step(env, True, unchecked)
    log(
        f"  unchecked {unchecked}: loss {loss.item():.6f}, peak off {want_peak / 2**20:.1f} MiB, on {peak / 2**20:.1f}"
    )
    assert torch.equal(loss, want_loss), f"loss {loss.item()} vs {want_loss.item()}"
    assert grads.keys() == want_grads.keys() and grads
    for name, grad in grads.items():
        assert torch.equal(grad, want_grads[name]), f"{name}: max diff {(grad - want_grads[name]).abs().max():.3e}"
    if not unchecked:
        assert peak <= want_peak - MESSAGE_BYTES // 2, f"peak {peak} B vs {want_peak} B off"


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_stacks", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    apply_inkling2_message_stacks()
    previous = os.environ.get(SWITCH)
    checks: dict[str, bool] = {}
    try:
        record_check(checks, "all_checkpointed", lambda: check_bit_equal_and_lower_peak(os.environ, ()))
        record_check(checks, "looped_unchecked", lambda: check_bit_equal_and_lower_peak(os.environ, (2, 5)))
    finally:
        if previous is None:
            os.environ.pop(SWITCH, None)
        else:
            os.environ[SWITCH] = previous
    return {"checks": checks}


if __name__ == "__main__":
    run()
