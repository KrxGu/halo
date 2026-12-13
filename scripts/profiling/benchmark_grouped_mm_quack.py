#!/usr/bin/env python
"""Inkling-2-Mini's frozen expert GEMMs at batch 1 on one GPU: ``F.grouped_mm`` against QuACK's varlen-M GEMM
(``quack.gemm_interface``) at fixed configs, for the two forwards and the two activation gradients. Each call is timed
as a replay of a CUDA graph holding ``--reps`` launches, after a JIT warm-up outside the graph. Prints ms per call and
QuACK's max abs/rel difference to ``F.grouped_mm``; the "halo" row is the shipped dispatch (``grouped_mm_quack``).

    python scripts/profiling/benchmark_grouped_mm_quack.py --out /tmp/quack.jsonl
    QUACK_CACHE_ENABLED=0 python scripts/profiling/benchmark_grouped_mm_quack.py --no-pdl
"""

import argparse
import functools
import inspect
import json
import os
import subprocess
import traceback

import quack
import torch
import torch.nn.functional as F
from quack import gemm_interface, gemm_sm100
from quack.gemm_config import GemmConfig

from halo.kernels.grouped_mm_quack import grouped_mm_quack, uses_quack_grouped_mm

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 128, 8, 2304, 1152
# (tile_m, tile_n, cluster_m, cluster_n, dynamic persistent); the last is QuACK's SM100 default.
CONFIGS = (
    (128, 128, 1, 1, True),
    (128, 192, 1, 1, True),
    (128, 256, 1, 1, True),
    (256, 256, 2, 1, True),
)


def _offsets(rows: int, generator: torch.Generator) -> torch.Tensor:
    """Cumulative int32 end offsets over ``EXPERTS`` groups holding ``rows`` in all, with a routing-like skew."""
    weights = torch.distributions.Gamma(torch.tensor(1.0), torch.tensor(1.0)).sample((EXPERTS,))
    picks = torch.multinomial(weights / weights.sum(), rows, replacement=True, generator=generator)
    return torch.cumsum(torch.bincount(picks, minlength=EXPERTS), 0).to(torch.int32).cuda()


def _projections(rows, gate_up, down):
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
    h = torch.randn(rows, INTERMEDIATE, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16)
    g_gate_up = torch.randn(rows, 2 * INTERMEDIATE, device="cuda", dtype=torch.bfloat16)
    return {
        "fwd_gate_up": (x, gate_up),
        "fwd_down": (h, down),
        "dgrad_down": (g, down.mT),
        "dgrad_gate_up": (g_gate_up, gate_up.mT),
    }


def _graph_ms(fn, reps: int, replays: int) -> float:
    """ms per ``fn`` call, from replays of a CUDA graph capturing ``reps`` calls (``fn`` must be warm)."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / (replays * reps)


def _quack_call(a, b, out, cu_seqlens, cfg):
    tile_m, tile_n, cluster_m, cluster_n, dynamic = cfg
    fields = {
        "tile_m": tile_m,
        "tile_n": tile_n,
        "cluster_m": cluster_m,
        "cluster_n": cluster_n,
        "pingpong": False,
        "is_dynamic_persistent": dynamic,
        "device_capacity": 10,
    }
    accepted = inspect.signature(GemmConfig).parameters
    config = GemmConfig(**{k: v for k, v in fields.items() if k in accepted})
    return lambda: gemm_interface.gemm_tuned.fn(a, b, out, cu_seqlens_m=cu_seqlens, config=config)


def _diff(out, ref):
    d = (out.float() - ref.float()).abs()
    return d.max().item(), (d.max() / ref.float().abs().max()).item()


def _describe_quack() -> None:
    print(f"quack {getattr(quack, '__version__', '?')} at {os.path.dirname(quack.__file__)}")
    print("gemm", inspect.signature(gemm_interface.gemm))
    print("gemm_tuned.fn", inspect.signature(gemm_interface.gemm_tuned.fn))
    print("GemmConfig", inspect.signature(GemmConfig))
    print(
        subprocess.run(
            ["grep", "-rn", "-i", "pdl", os.path.dirname(quack.__file__), "--include=*.py"],
            capture_output=True,
            text=True,
        ).stdout[:3000]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 49152])
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument(
        "--no-pdl", action="store_true", help="build QuACK's kernels without programmatic dependent launch"
    )
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.no_pdl:  # before any compile; run with QUACK_CACHE_ENABLED=0, as the cache key leaves use_pdl out
        init = gemm_sm100.GemmSm100.__init__

        @functools.wraps(init)
        def init_without_pdl(self, *pos, **kwargs):
            init(self, *pos, **(kwargs | {"use_pdl": False}))
            print(f"{type(self).__name__} built with use_pdl={self.use_pdl}", flush=True)

        gemm_sm100.GemmSm100.__init__ = init_without_pdl
    _describe_quack()
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    gate_up = torch.randn(EXPERTS, HIDDEN, 2 * INTERMEDIATE, device="cuda", dtype=torch.bfloat16) * 0.02
    down = torch.randn(EXPERTS, INTERMEDIATE, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.02
    print(f"{torch.cuda.get_device_name()} torch {torch.__version__}: {EXPERTS} experts, top-{TOP_K}, skewed routing")
    broken = set()
    for tokens in args.tokens:
        rows = tokens * TOP_K
        offs = _offsets(rows, generator)
        cu_seqlens = torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), offs])
        for name, (a, b) in _projections(rows, gate_up, down).items():
            ref = F.grouped_mm(a, b, offs=offs)
            torch_ms = _graph_ms(lambda a=a, b=b, offs=offs: F.grouped_mm(a, b, offs=offs), args.reps, args.replays)
            print(f"{tokens:>6} {rows // EXPERTS:>5}r/e {name:<14} torch {torch_ms:8.4f} ms", flush=True)
            if uses_quack_grouped_mm(a, b, offs):
                shipped = grouped_mm_quack(a, b, offs)
                torch.cuda.synchronize()
                shipped_ms = _graph_ms(
                    lambda a=a, b=b, offs=offs: grouped_mm_quack(a, b, offs), args.reps, args.replays
                )
                print(
                    f"{'':>19} halo  {shipped_ms:8.4f} ms  {torch_ms / shipped_ms:5.2f}x  bit-equal "
                    f"{torch.equal(shipped, ref)}",
                    flush=True,
                )
                if args.out:
                    with open(args.out, "a") as handle:
                        handle.write(
                            json.dumps(
                                {
                                    "tokens": tokens,
                                    "gemm": name,
                                    "config": "halo",
                                    "torch_ms": torch_ms,
                                    "quack_ms": shipped_ms,
                                    "bit_equal": torch.equal(shipped, ref),
                                    "pdl": not args.no_pdl,
                                }
                            )
                            + "\n"
                        )
            for cfg in CONFIGS:
                if (name, cfg) in broken:
                    continue
                out = torch.empty(rows, b.shape[-1], device="cuda", dtype=torch.bfloat16)
                fn = _quack_call(a, b, out, cu_seqlens, cfg)
                record = {
                    "tokens": tokens,
                    "rows_per_expert": rows // EXPERTS,
                    "gemm": name,
                    "config": list(cfg),
                    "torch_ms": torch_ms,
                    "pdl": not args.no_pdl,
                }
                try:
                    fn()  # JIT compile outside timing
                    torch.cuda.synchronize()
                    record["max_abs"], record["max_rel"] = _diff(out, ref)
                    record["quack_ms"] = _graph_ms(fn, args.reps, args.replays)
                    print(
                        f"{'':>19} quack {cfg} {record['quack_ms']:8.4f} ms  {torch_ms / record['quack_ms']:5.2f}x"
                        f"  abs {record['max_abs']:.2e} rel {record['max_rel']:.2e}",
                        flush=True,
                    )
                except Exception as error:  # noqa: BLE001 - one config failing must not end the session
                    broken.add((name, cfg))
                    record["error"] = repr(error)[:500]
                    print(f"{'':>19} quack {cfg} FAILED: {record['error']}", flush=True)
                    traceback.print_exc()
                    torch.cuda.synchronize()
                if args.out:
                    with open(args.out, "a") as handle:
                        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
