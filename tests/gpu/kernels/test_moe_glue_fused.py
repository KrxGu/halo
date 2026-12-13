#!/usr/bin/env python
"""``HALO_FUSED_MOE_GLUE``'s sort+permute node equals the unfused sort then ``MoEGatherPermute``, bit for bit, forward
and backward, including DeepEP's -1 padded ids and ``top_k`` that is no power of two."""

import torch

from halo.kernels.moe_glue_fused import sort_permute
from halo.kernels.moe_permute import MoEGatherPermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check

# (tokens, top_k, local experts, hidden, fraction of slots routed to a non-local id)
CASES = (
    (517, 8, 32, 2304, 0.0),
    (64, 4, 16, 100, 0.0),
    (33, 6, 8, 1025, 0.0),
    (1, 8, 32, 2304, 0.0),
    (700, 8, 32, 704, 0.3),
    (9000, 8, 32, 2304, 0.0),
    (9001, 6, 16, 1025, 0.0),
)


def _unfused(tokens, experts, weights, n_local, counts):
    sorted_idx, sorted_weights, sorted_ids, offs, inv_map = sort_routing_by_expert(experts, weights, n_local, counts)
    return MoEGatherPermute.apply(tokens, sorted_idx, inv_map), sorted_idx, sorted_weights, sorted_ids, offs, inv_map


def check_case(n_tokens, top_k, n_local, hidden, dropped):
    generator = torch.Generator(device="cuda").manual_seed(n_tokens + hidden)
    experts = torch.randint(0, n_local, (n_tokens, top_k), generator=generator, device="cuda")
    counts = None
    if dropped:
        experts = torch.where(torch.rand(experts.shape, generator=generator, device="cuda") < dropped, -1, experts)
        local = experts[experts >= 0]
        counts = tuple(int(c) for c in torch.bincount(local, minlength=n_local).tolist())
    tokens = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=torch.bfloat16)
    weights = torch.rand(n_tokens, top_k, generator=generator, device="cuda")
    grad = torch.randn(
        sum(counts) if counts else n_tokens * top_k, hidden, generator=generator, device="cuda"
    ).bfloat16()
    grad_w = torch.randn(grad.shape[0], generator=generator, device="cuda")
    results = []
    for run in (_unfused, sort_permute):
        t, w = tokens.clone().requires_grad_(True), weights.clone().requires_grad_(True)
        outs = run(t, experts, w, n_local, counts)
        torch.autograd.backward([outs[0], outs[2]], [grad, grad_w])
        results.append((outs, t.grad, w.grad))
    (ref, ref_gt, ref_gw), (got, got_gt, got_gw) = results
    for name, a, b in zip(("tokens", "idx", "weights", "ids", "offs", "inv_map"), ref, got, strict=False):
        assert torch.equal(a, b), name
    assert torch.equal(ref_gt, got_gt), "grad tokens"
    assert torch.equal(ref_gw, got_gw), "grad weights"


@gpu_test_main(exact_world_size=1, prefix="moe_glue_fused", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for case in CASES:
        record_check(checks, f"sort_permute_bit_equal[{case}]", lambda: check_case(*case))
    return {"checks": checks}


if __name__ == "__main__":
    run()
