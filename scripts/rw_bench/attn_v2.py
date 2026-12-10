#!/usr/bin/env python
"""HALO_ATTN_V2 against the current attention kernels on Inkling-2-Mini's layers: per-kernel device ms and the max abs /
rel differences of the outputs and gradients. ~2 min on a B300.
``python scripts/rw_bench/attn_v2.py [--shape 3x16384] [--window 1024|0] [--budget 150] [--small]``
``--small`` runs only the random-shape correctness checks (any CUDA card)."""

import argparse
import json
import os
import tempfile
import time

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="attn_v2.json")
ap.add_argument("--shape", default="3x16384")
ap.add_argument("--window", type=int, default=int(os.environ.get("ATTN_V2_WINDOW", "1024")), help="0 = full attention layer")
ap.add_argument("--budget", type=float, default=170.0)
ap.add_argument("--no-small", action="store_true", default=os.environ.get("ATTN_V2_NO_SMALL") == "1", help="skip the random-shape correctness checks")
ap.add_argument("--iters", type=int, default=3)
ap.add_argument("--small", action="store_true", default=os.environ.get("ATTN_V2_SMALL") == "1")
ap.add_argument("--fwd-only", action="store_true", default=os.environ.get("ATTN_V2_FWD_ONLY") == "1", help="forward only (no backward), real shape")
args = ap.parse_args()
os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="attn_v2_triton_"))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from halo.kernels import relative_attention as ra  # noqa: E402
from halo.models.attention.inkling2_relative_flex import _row_reach  # noqa: E402

H, KV, D, E, R = 24, 8, 128, 1024, 16
DEV, DT = torch.device("cuda"), torch.bfloat16
NAMES = ("_forward_kernel", "_forward_v2_kernel", "_dkv_kernel", "_dkv_v2_kernel", "_dq_kernel", "_dq_v2_kernel", "_dq_full_v2_kernel", "_logits_fast_kernel", "_logits_kernel")


def make(batch, length, window, seed=0, heads=H, kv=KV, padded=True):
    g = torch.Generator(DEV).manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device=DEV, dtype=DT, generator=g)  # noqa: E731
    pos = torch.zeros(batch, length, dtype=torch.long)
    valid = torch.ones(batch, length, dtype=torch.long)
    cap = length - max(length // 25, 1) if padded else length
    for b in range(batch):
        at = 0
        while at < cap:
            n = min(int(torch.randint(max(min(300, cap // 3), 1), max(length // 2, 2), (1,))), cap - at)
            pos[b, at : at + n] = torch.arange(n)
            at += n
        if padded:
            pos[b, cap:] = torch.arange(length - cap)
            valid[b, cap:] = 0
    d = dict(q=rnd(batch, heads, length, D), k=rnd(batch, kv, length, D), v=rnd(batch, kv, length, D),
             states=rnd(batch, length, heads, R), proj=rnd(R, E) * 0.1, sinks=rnd(batch, heads, length, 1),
             gout=rnd(batch, length, heads, D))
    d["window"] = window
    d["reach"] = _row_reach(pos.to(DEV), valid.to(DEV), window or None, batch, length)
    return d


def run(d):
    q, k, v, st = (d[n].detach().clone().requires_grad_() for n in ("q", "k", "v", "states"))
    first, last, vld = d["reach"]
    window = d["window"] or None
    logits = ra.skewed_relative_logits(st, d["proj"])
    out = ra.RelativeAttention.apply(q, k, v, logits, d["sinks"], first, last, vld, D**-0.5, None, E, None, window)
    if args.fwd_only:
        return (out.detach(),)
    out.backward(d["gout"])
    return out.detach(), q.grad, k.grad, v.grad, st.grad


def delta(a, b):
    worst_abs = max((x.float() - y.float()).abs().max().item() for x, y in zip(a, b))
    worst_rel = max(((x.float() - y.float()).norm() / y.float().norm().clamp(min=1e-12)).item() for x, y in zip(a, b))
    return worst_abs, worst_rel


def measure(d):
    for _ in range(2):
        res = run(d)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(args.iters):
            res = run(d)
        torch.cuda.synchronize()
    times = {}
    for ev in prof.key_averages():
        total = getattr(ev, "self_device_time_total", None)
        total = ev.self_cuda_time_total if total is None else total
        for name in NAMES:
            if ev.key == name or ev.key.startswith(name + "_"):
                times[name] = times.get(name, 0.0) + total / 1000.0 / args.iters
    return times, res


def both(d, timing):
    out = {}
    for label, flag in (("current", "0"), ("v2", "1")):
        os.environ["HALO_ATTN_V2"] = flag
        ra._logits_tables.clear()
        out[label] = measure(d) if timing else (None, run(d))
    return out


if args.fwd_only:
    args.small = True
    batch, length = (int(x) for x in args.shape.split("x"))
    d = make(batch, length, args.window)
    for tile in (None, "128,128,2", "128,64,4"):
        if tile:
            os.environ["HALO_ATTN_V2_TILE"] = tile
        try:
            r = both(d, True)
        except Exception as ex:  # noqa: BLE001
            print("tile", tile, "failed:", type(ex).__name__, str(ex)[:120])
            continue
        (t0, res0), (t1, res1) = r["current"], r["v2"]
        lg = t0.get("_logits_fast_kernel", 0) + t0.get("_logits_kernel", 0)
        ab, rl = delta(res1, res0)
        print(f"forward {args.shape} window {args.window} v2 tile {tile or 'default (128,64,3)'}: out max_abs {ab:.2e} max_rel {rl:.2e}")
        print(f"  current: forward {t0.get('_forward_kernel', 0):.3f} ms + logits {lg:.3f} ms")
        print(f"  v2     : forward {t1.get('_forward_v2_kernel', 0):.3f} ms + logits {t1.get('_logits_fast_kernel', 0) + t1.get('_logits_kernel', 0):.3f} ms", flush=True)
    raise SystemExit

report = {"device": torch.cuda.get_device_name(), "cases": {}}
small = [(1, 256, 64, 24, 8), (2, 1000, 0, 24, 8), (1, 2048, 1024, 24, 8), (2, 777, 300, 8, 8), (3, 4096, 1024, 24, 8)]
worst = (0.0, 0.0)
if not args.no_small:
    for i, (b, n, w, hh, kk) in enumerate(small):
        d = make(b, n, w, seed=i, heads=hh, kv=kk)
        r = both(d, False)
        names = ("out", "dq", "dk", "dv", "dstates")
        for nm, x, y in zip(names, r["v2"][1], r["current"][1]):
            assert torch.isfinite(x.float()).all(), (b, n, w, nm, "nonfinite")
        for nm, x, y in zip(names, r["v2"][1], r["current"][1]):
            xf, yf = x.float(), y.float()
            print(f"    {nm:8} max_abs {(xf - yf).abs().max().item():.2e} max_rel {((xf - yf).norm() / yf.norm().clamp(min=1e-12)).item():.2e}")
        ab, rl = delta(r["v2"][1], r["current"][1])
        worst = (max(worst[0], ab), max(worst[1], rl))
        print(f"small {b}x{n} window {w} heads {hh}/{kk}: max_abs {ab:.2e} max_rel {rl:.2e}", flush=True)
report["small_worst"] = worst
# (forward tile, dkv tile, dq tile) per combo, each "bm,bn,stages"; one combo = one profiled forward + backward
FULL_COMBOS = [("128,64,2", "64,64,3", "128,64,2"), ("128,64,2", "64,64,2", "128,64,3"), ("128,64,2", "32,64,3", "64,64,3"),
               ("128,64,2", "32,128,2", "128,64,4")]
COMBOS = FULL_COMBOS if args.window == 0 else [("128,64,3", "64,64,2", "128,128,3"), ("128,64,4", "32,128,2", "128,64,3"), ("128,64,2", "64,64,3", "64,128,3"),
          ("128,64,3", "32,64,3", "128,64,4")]
if not args.small:
    batch, length = (int(x) for x in args.shape.split("x"))
    d = make(batch, length, args.window)
    os.environ["HALO_ATTN_V2"] = "0"
    ra._logits_tables.clear()
    t0, res0 = measure(d)
    lg0 = t0.get("_logits_fast_kernel", 0) + t0.get("_logits_kernel", 0)
    print(f"real {args.shape} window {args.window}, CURRENT per call: forward {t0.get('_forward_kernel', 0):.3f} dkv {t0.get('_dkv_kernel', 0):.3f} "
          f"dq {t0.get('_dq_kernel', 0):.3f} logits {lg0:.3f} ms", flush=True)
    report["real"] = {"shape": args.shape, "window": args.window, "current": t0, "combos": {}}
    os.environ["HALO_ATTN_V2"] = "1"
    for fwd_t, dkv_t, dq_t in COMBOS:
        os.environ["HALO_ATTN_V2_TILE"] = fwd_t
        os.environ["HALO_ATTN_V2_BWD_TILE"] = f"dkv={dkv_t};dq_full={dq_t}" if args.window == 0 else f"dkv={dkv_t};dq={dq_t}"
        ra._logits_tables.clear()
        label = f"fwd {fwd_t} | dkv {dkv_t} | dq {dq_t}"
        try:
            t1, res1 = measure(d)
        except Exception as ex:  # noqa: BLE001  one config failing must not stop the others
            print(f"v2 [{label}] FAILED: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            report["real"]["combos"][label] = {"error": str(ex)[:200]}
            continue
        ab, rl = delta(res1, res0)
        print(f"v2 [{label}]  max_abs {ab:.2e} max_rel {rl:.2e}", flush=True)
        for n, key in (("forward", "_forward"), ("dkv", "_dkv"), ("dq", "_dq")):
            a, b = t0.get(key + "_kernel", 0), t1.get(key + "_v2_kernel", 0) + (t1.get("_dq_full_v2_kernel", 0) if n == "dq" else 0)
            print(f"    {n:8} current {a:7.3f}  v2 {b:7.3f}  delta {b - a:+7.3f} ms ({(b / a - 1) * 100 if a else 0:+.0f}%)")
        report["real"]["combos"][label] = {"times": t1, "max_abs": ab, "max_rel": rl}
        if time.time() - T0 > args.budget:
            print("budget reached, stopping", flush=True)
            break
report["elapsed_s"] = round(time.time() - T0, 1)
json.dump(report, open(args.out, "w"), indent=1)
print("elapsed", report["elapsed_s"])
