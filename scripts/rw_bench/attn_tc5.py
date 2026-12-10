#!/usr/bin/env python
"""B300 (or any GPU) timing of the HALO_ATTN_TC5 key-gradient kernel and tile variants against the current kernels, on
Inkling-2-Mini's window-1024 layer, one shape. Prints per-kernel device ms and the max abs / relative difference of the
outputs and grads against the current kernels. ~2 min on a B300.
``ATTN_TC5_OUT=/path.json python scripts/rw_bench/attn_tc5.py [--shape 3x16384] [--budget 150]``"""

import argparse
import json
import os
import tempfile
import time

T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.environ.get("ATTN_TC5_OUT", "attn_tc5.json"))
ap.add_argument("--shape", default="3x16384")
ap.add_argument("--budget", type=float, default=150.0)
ap.add_argument("--iters", type=int, default=3)
args = ap.parse_args()
os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="attn_tc5_triton_"))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from halo.kernels import relative_attention as ra  # noqa: E402
from halo.models.attention.inkling2_relative_flex import _row_reach  # noqa: E402

H, KV, D, E, R, WINDOW = 24, 8, 128, 1024, 16, 1024
DEV, DT = torch.device("cuda"), torch.bfloat16
KERNELS = ("_forward_kernel", "_dkv_kernel", "_dk_from_ds_kernel", "_dq_kernel")
batch, length = (int(x) for x in args.shape.split("x"))
g = torch.Generator(DEV).manual_seed(0)
rnd = lambda *s: torch.randn(*s, device=DEV, dtype=DT, generator=g)  # noqa: E731
pos = torch.zeros(batch, length, dtype=torch.long)
valid = torch.ones(batch, length, dtype=torch.long)
cap = length - max(length // 25, 1)
for b in range(batch):
    at = 0
    while at < cap:
        n = min(int(torch.randint(300, max(length // 2, 301), (1,))), cap - at)
        pos[b, at : at + n] = torch.arange(n)
        at += n
    pos[b, cap:] = torch.arange(length - cap)
    valid[b, cap:] = 0
d = dict(q=rnd(batch, H, length, D), k=rnd(batch, KV, length, D), v=rnd(batch, KV, length, D),
         states=rnd(batch, length, H, R), proj=rnd(R, E) * 0.1, sinks=rnd(batch, H, length, 1),
         gout=rnd(batch, length, H, D))
first, last, vld = _row_reach(pos.to(DEV), valid.to(DEV), WINDOW, batch, length)


def run():
    q, k, v, st = (d[n].detach().clone().requires_grad_() for n in ("q", "k", "v", "states"))
    logits = ra.skewed_relative_logits(st, d["proj"])
    out = ra.RelativeAttention.apply(q, k, v, logits, d["sinks"], first, last, vld, D**-0.5, None, E, None, WINDOW)
    out.backward(d["gout"])
    return out.detach(), q.grad, k.grad, v.grad, st.grad


def measure():
    for _ in range(2):
        res = run()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(args.iters):
            res = run()
        torch.cuda.synchronize()
    times = {}
    for ev in prof.key_averages():
        total = getattr(ev, "self_device_time_total", None)
        total = ev.self_cuda_time_total if total is None else total
        for name in KERNELS:
            if ev.key == name or ev.key.startswith(name + "_"):
                times[name] = times.get(name, 0.0) + total / 1000.0 / args.iters
    return times, res


def delta(a, b):
    worst_abs = max((x.float() - y.float()).abs().max().item() for x, y in zip(a, b))
    worst_rel = max(((x.float() - y.float()).norm() / y.float().norm().clamp(min=1e-12)).item() for x, y in zip(a, b))
    return worst_abs, worst_rel


# name -> (env, tile overrides {kernel: (bm, bn, warps, stages)})
VARIANTS = {
    "current": ({}, {}),
    "dq stages 1": ({}, {"dq": (128, 64, 8, 1)}),
    "dk from ds (32,128,8,3)": ({"HALO_ATTN_DK_FROM_DS": "1"}, {}),
    "dk from ds, dkv 4 warps": ({"HALO_ATTN_DK_FROM_DS": "1"}, {"dkv": (32, 128, 4, 3)}),
    "dk from ds, dkv st2": ({"HALO_ATTN_DK_FROM_DS": "1"}, {"dkv": (32, 128, 8, 2)}),
    "dk from ds, dk kernel (64,128,8,2)": ({"HALO_ATTN_DK_FROM_DS": "1", "HALO_ATTN_DK_BM": "64", "HALO_ATTN_DK_STAGES": "2"}, {}),
    "dk from ds, dk kernel 4w": ({"HALO_ATTN_DK_FROM_DS": "1", "HALO_ATTN_DK_WARPS": "4"}, {}),
    "dk from ds + TC5 dkv (32,128,8,3)": ({"HALO_ATTN_DK_FROM_DS": "1", "HALO_ATTN_TC5": "1"}, {}),
    "dk from ds + TC5 dkv (64,64,8,3)": ({"HALO_ATTN_DK_FROM_DS": "1", "HALO_ATTN_TC5": "1"}, {"dkv": (64, 64, 8, 3)}),
    "dk from ds, dkv (64,128,8,2)": ({"HALO_ATTN_DK_FROM_DS": "1"}, {"dkv": (64, 128, 8, 2)}),
    "dk from ds + dq st1 + fast logits": ({"HALO_ATTN_DK_FROM_DS": "1", "HALO_FAST_ATTN_LOGITS": "1"}, {"dq": (128, 64, 8, 1)}),
}
real_tiles = ra._tiles
base_cfg = dict(real_tiles(DEV))
report = {"device": torch.cuda.get_device_name(), "shape": args.shape, "variants": {}}
ref = ref_times = None
print(f"{'variant':32}  {'sum':>7}  max_abs  max_rel")
for name, (env, tiles) in VARIANTS.items():
    if time.time() - T0 > args.budget:
        print("budget spent, skipping", name)
        continue
    for key in ("HALO_ATTN_TC5", "HALO_FAST_ATTN_LOGITS", "HALO_ATTN_DQ_STAGES", "HALO_ATTN_DK_FROM_DS", "HALO_ATTN_DK_BM", "HALO_ATTN_DK_STAGES", "HALO_ATTN_DK_WARPS"):
        os.environ.pop(key, None)
    os.environ.update(env)
    ra._logits_tables.clear()
    ra._tiles = lambda device, t=tiles: {**base_cfg, **t}  # noqa: B023
    try:
        times, res = measure()
    except Exception as ex:  # noqa: BLE001
        print(f"{name:36} ERROR {type(ex).__name__}: {str(ex)[:80]}")
        report["variants"][name] = {"error": str(ex)[:200]}
        continue
    if ref is None:
        ref, ref_times = res, times
    ab, rl = delta(res, ref)
    t = [times.get(k, 0.0) for k in KERNELS]
    print(f"{name:36} {t[0]:7.3f} {t[1]:7.3f} {t[2]:7.3f} {t[3]:7.3f} {sum(t):7.3f}  {ab:.2e} {rl:.2e}")
    report["variants"][name] = {"ms": dict(zip(KERNELS, t)), "max_abs": ab, "max_rel": rl}
ra._tiles = real_tiles
report["elapsed_s"] = round(time.time() - T0, 1)
json.dump(report, open(args.out, "w"), indent=1)
print("JSON", os.path.abspath(args.out), "elapsed", report["elapsed_s"])
