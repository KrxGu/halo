#!/usr/bin/env python
"""Inkling-2-Mini's expert grouped GEMMs at batch 1 on one GPU: ``F.grouped_mm`` against the few-rows Triton kernel
(``HALO_GROUPED_MM_FEW_ROWS``) at its picked tile and a small sweep, per token count and projection (forward and the
activation gradient, whose weight is a transposed view). Prints ms per call, the speedup, how many outputs differ from
``F.grouped_mm`` and each kernel's max relative error against an fp32 reference.

    python scripts/profiling/benchmark_grouped_mm_few_rows.py
    python scripts/profiling/benchmark_grouped_mm_few_rows.py --tokens 4096 --no-sweep --out /tmp/gmm.jsonl
"""

import argparse
import json

import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm_few_rows import TileConfig, grouped_mm_few_rows, pick_config

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 128, 8, 2304, 1152
SWEEP = (
    TileConfig(64, 128, 64, 4, 4, 2),
    TileConfig(64, 256, 64, 3, 8, 1),
    TileConfig(128, 128, 64, 4, 8, 1),
    TileConfig(128, 256, 64, 3, 8, 1),
    TileConfig(64, 128, 128, 3, 4, 2),
)


def _offsets(rows: int, skew: bool, generator: torch.Generator) -> torch.Tensor:
    """Cumulative int32 end offsets over ``EXPERTS`` groups holding ``rows`` in all: even, or a routing-like skew."""
    if not skew:
        counts = torch.full((EXPERTS,), rows // EXPERTS, dtype=torch.int64)
    else:
        weights = torch.distributions.Gamma(torch.tensor(1.0), torch.tensor(1.0)).sample((EXPERTS,))
        counts = torch.multinomial(weights / weights.sum(), rows, replacement=True, generator=generator)
        counts = torch.bincount(counts, minlength=EXPERTS)
    return torch.cumsum(counts, 0).to(torch.int32).cuda()


def _projections(rows: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    gate_up = torch.randn(EXPERTS, HIDDEN, 2 * INTERMEDIATE, device="cuda", dtype=torch.bfloat16) * 0.02
    down = torch.randn(EXPERTS, INTERMEDIATE, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
    h = torch.randn(rows, INTERMEDIATE, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
    g_gate_up = torch.randn(rows, 2 * INTERMEDIATE, device="cuda", dtype=torch.bfloat16)
    return {
        "fwd_gate_up": (x, gate_up),
        "fwd_down": (h, down),
        "dgrad_down": (g, down.transpose(1, 2)),
        "dgrad_gate_up": (g_gate_up, gate_up.transpose(1, 2)),
    }


def _fp32_reference(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    ends = offs.tolist()
    spans = zip([0, *ends[:-1]], ends, strict=True)
    return torch.cat([a[s:e].float() @ b[g].float() for g, (s, e) in enumerate(spans)])


def _time_ms(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _max_rel_err(out: torch.Tensor, reference: torch.Tensor) -> float:
    return ((out.float() - reference).abs().max() / reference.abs().max()).item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--even", action="store_true", help="even rows per expert instead of a routing-like skew")
    parser.add_argument("--no-sweep", dest="sweep", action="store_false", help="time only the picked tile config")
    parser.add_argument("--out", help="append one JSON record per row here")
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False  # the image defaults to TF32, which would blur the reference
    print(f"{torch.cuda.get_device_name()}: {EXPERTS} experts, top-{TOP_K}, hidden {HIDDEN}, inter {INTERMEDIATE}")
    print(
        f"{'tokens':>6} {'gemm':<14} {'config':<26} {'torch ms':>9} {'triton ms':>9} {'speedup':>7} {'diff':>9} "
        f"{'rel err t/tr':>19}"
    )
    for tokens in args.tokens:
        rows = tokens * TOP_K
        offs = _offsets(rows, not args.even, generator)
        for name, (a, b) in _projections(rows).items():
            reference = _fp32_reference(a, b, offs)
            stock = F.grouped_mm(a, b, offs=offs)
            stock_ms = _time_ms(lambda a=a, b=b, offs=offs: F.grouped_mm(a, b, offs=offs), args.iters)
            picked = pick_config(rows, EXPERTS)
            configs = [picked, *(c for c in SWEEP if c != picked)] if args.sweep else [picked]
            for cfg in configs:
                out = grouped_mm_few_rows(a, b, offs, cfg)
                ms = _time_ms(lambda a=a, b=b, cfg=cfg, offs=offs: grouped_mm_few_rows(a, b, offs, cfg), args.iters)
                record = {
                    "tokens": tokens,
                    "gemm": name,
                    "config": list(cfg),
                    "picked": cfg == picked,
                    "torch_ms": stock_ms,
                    "triton_ms": ms,
                    "outputs_differing": int((out != stock).sum()),
                    "outputs": out.numel(),
                    "torch_rel_err": _max_rel_err(stock, reference),
                    "triton_rel_err": _max_rel_err(out, reference),
                }
                tag = ("*" if cfg == picked else " ") + ",".join(map(str, cfg))
                print(
                    f"{tokens:>6} {name:<14} {tag:<26} {stock_ms:>9.3f} {ms:>9.3f} {stock_ms / ms:>6.2f}x "
                    f"{record['outputs_differing'] / record['outputs']:>8.2%} "
                    f"{record['torch_rel_err']:>9.2e}/{record['triton_rel_err']:.2e}"
                )
                if args.out:
                    with open(args.out, "a") as handle:
                        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
