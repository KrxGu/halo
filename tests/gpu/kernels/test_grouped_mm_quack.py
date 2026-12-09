#!/usr/bin/env python
"""QuACK's grouped GEMM (``HALO_GROUPED_MM_QUACK``) is bit-equal to ``F.grouped_mm`` through ``grouped_mm``'s
forward and input gradient at Inkling-2-Mini's expert shapes, empty experts included, and takes only the calls its gate
admits: SM100 and SM103 (the latter behind its own switch), at most ``QUACK_MAX_MEAN_ROWS`` mean rows per expert, weights at least ``QUACK_MIN_DIM`` wide."""

import os

import torch

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.grouped_mm_quack import (
    QUACK_CAPABILITIES,
    QUACK_MAX_MEAN_ROWS,
    QUACK_MIN_DIM,
    SM103,
    uses_quack_grouped_mm,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
EXPERTS, HIDDEN, INTERMEDIATE = 128, 2304, 1152
# Mean rows per expert: one, a few, and the gate's edge.
MEAN_ROWS = (1, 64, QUACK_MAX_MEAN_ROWS)


def _skewed_offsets(mean_rows: int, seed: int) -> torch.Tensor:
    """Routing-like counts summing to ``mean_rows * EXPERTS``, with two experts forced empty."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.distributions.Gamma(torch.tensor(1.0), torch.tensor(1.0)).sample((EXPERTS,))
    weights[[3, EXPERTS - 1]] = 0.0
    picks = torch.multinomial(weights / weights.sum(), mean_rows * EXPERTS, replacement=True, generator=generator)
    return torch.cumsum(torch.bincount(picks, minlength=EXPERTS), 0).to(torch.int32).to(DEV)


def _weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "gate_up": torch.randn(EXPERTS, HIDDEN, 2 * INTERMEDIATE, device=DEV, dtype=torch.bfloat16) * 0.02,
        "down": torch.randn(EXPERTS, INTERMEDIATE, HIDDEN, device=DEV, dtype=torch.bfloat16) * 0.02,
    }


def _run(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, grad: torch.Tensor, quack: bool):
    """Forward and input gradient through ``grouped_mm`` against a frozen weight."""
    os.environ["HALO_GROUPED_MM_QUACK"] = "1" if quack else "0"
    try:
        x = x.detach().requires_grad_(True)
        out = grouped_mm(x, weight, offs=offs)
        out.backward(grad)
        return out.detach(), x.grad
    finally:
        os.environ.pop("HALO_GROUPED_MM_QUACK", None)


def test_bit_equal_to_torch_at_the_expert_shapes():
    for name, weight in _weights().items():
        for mean_rows in MEAN_ROWS:
            offs = _skewed_offsets(mean_rows, seed=mean_rows)
            rows = int(offs[-1])
            x = torch.randn(rows, weight.shape[1], device=DEV, dtype=torch.bfloat16)
            grad = torch.randn(rows, weight.shape[2], device=DEV, dtype=torch.bfloat16)
            # Anti-vacuity: both GEMMs of the pair must take QuACK, or the comparison is torch against itself.
            assert uses_quack_grouped_mm(x, weight, offs), f"{name} forward at {mean_rows} rows/expert not admitted"
            assert uses_quack_grouped_mm(grad, weight.mT, offs), f"{name} input grad at {mean_rows} not admitted"
            out_q, dx_q = _run(x, weight, offs, grad, quack=True)
            out_t, dx_t = _run(x, weight, offs, grad, quack=False)
            assert torch.equal(out_q, out_t), (
                f"{name} forward at {mean_rows} rows/expert differs: max {(out_q.float() - out_t.float()).abs().max():.3e}"
            )
            assert torch.equal(dx_q, dx_t), (
                f"{name} input grad at {mean_rows} rows/expert differs: max {(dx_q.float() - dx_t.float()).abs().max():.3e}"
            )
            log(f"  {name} {mean_rows} rows/expert ({rows} rows): forward and input grad bit-equal")


def test_the_gate_leaves_other_calls_to_torch():
    weight = _weights()["down"]
    offs = _skewed_offsets(QUACK_MAX_MEAN_ROWS + 1, seed=1)
    x = torch.randn(int(offs[-1]), INTERMEDIATE, device=DEV, dtype=torch.bfloat16)
    assert not uses_quack_grouped_mm(x, weight, offs), "past QUACK_MAX_MEAN_ROWS torch's kernel must run"
    offs = _skewed_offsets(64, seed=2)
    x = torch.randn(int(offs[-1]), INTERMEDIATE, device=DEV, dtype=torch.bfloat16)
    lora_a = torch.randn(EXPERTS, INTERMEDIATE, 16, device=DEV, dtype=torch.bfloat16)
    assert QUACK_MIN_DIM > 16 and not uses_quack_grouped_mm(x, lora_a, offs), "a LoRA-rank weight must stay on torch"
    assert not uses_quack_grouped_mm(x.float(), weight.float(), offs), "fp32 must stay on torch"
    os.environ["HALO_GROUPED_MM_QUACK"] = "0"
    try:
        assert not uses_quack_grouped_mm(x, weight, offs), "HALO_GROUPED_MM_QUACK=0 must keep torch's kernel"
    finally:
        os.environ.pop("HALO_GROUPED_MM_QUACK", None)
    log("  past the row cap, LoRA rank, fp32 and the switch off: torch's kernel")


def test_only_sm10x_takes_quack():
    weight = _weights()["down"]
    offs = _skewed_offsets(64, seed=3)
    x = torch.randn(int(offs[-1]), INTERMEDIATE, device=DEV, dtype=torch.bfloat16)
    capability = torch.cuda.get_device_capability()
    admitted = capability in QUACK_CAPABILITIES
    assert uses_quack_grouped_mm(x, weight, offs) == admitted, (
        f"capability {capability}: QuACK must run on {QUACK_CAPABILITIES} and nowhere else"
    )
    os.environ["HALO_GROUPED_MM_QUACK_SM103"] = "0"
    try:
        assert uses_quack_grouped_mm(x, weight, offs) == (admitted and capability != SM103), (
            f"capability {capability}: HALO_GROUPED_MM_QUACK_SM103=0 must switch off SM103 alone"
        )
    finally:
        os.environ.pop("HALO_GROUPED_MM_QUACK_SM103", None)
    log(f"  capability {capability}: QuACK {'on' if admitted else 'off'}")


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_quack", partial_state=False)
def run(ctx) -> dict:
    log(f"QuACK grouped-GEMM tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "only_sm10x_takes_quack", test_only_sm10x_takes_quack)
    if torch.cuda.get_device_capability() in QUACK_CAPABILITIES:
        record_check(checks, "bit_equal_to_torch_at_the_expert_shapes", test_bit_equal_to_torch_at_the_expert_shapes)
        record_check(checks, "the_gate_leaves_other_calls_to_torch", test_the_gate_leaves_other_calls_to_torch)
    return {"checks": checks}


if __name__ == "__main__":
    run()
