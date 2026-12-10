#!/usr/bin/env python
"""Compile the relative-attention kernels for sm_103a WITHOUT a B300 and count tensor-core instructions per kernel.
``python scripts/rw_bench/ptx_probe.py [--arch 103] [--dump DIR]``. Needs only triton (any GPU or none)."""

import argparse
import os
import re
import sys

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from halo.kernels import relative_attention as ra  # noqa: E402

BF, F32, I32 = "*bf16", "*fp32", "*i32"
TAGS = ("tcgen05.mma", "tcgen05.ld", "tcgen05.st", "mma.sync", "wgmma", "cp.async.bulk", "cp.async.commit", "ldmatrix", "st.local", "ld.local")


def build(name, cfg):
    bm, bn, d = cfg["bm"], cfg["bn"], cfg.get("d", 128)
    strides = {"stride_bias_b": "i32", "stride_bias_h": "i32", "stride_bias_l": "i32"}
    scal = {"length": "i32", "extent": "i32", "scale": "fp32", "heads": "i32", "group": "i32", **strides}
    if name == "fwd":
        ptrs = dict(q_ptr=BF, k_ptr=BF, v_ptr=BF, bias_ptr=BF, first_ptr=I32, valid_ptr=I32, sinks_ptr=BF, out_ptr=BF, lse_ptr=F32)
        const = dict(BLOCK_M=bm, BLOCK_N=bn, D=d, PRECISION="tf32", BRANCHLESS=cfg.get("v2", True))
        return ra._forward_kernel, {**ptrs, **scal}, const
    if name == "dq":
        ptrs = dict(q_ptr=BF, k_ptr=BF, v_ptr=BF, bias_ptr=BF, first_ptr=I32, valid_ptr=I32, do_ptr=BF, lse_ptr=F32, delta_ptr=F32, dq_ptr=BF, dbias_ptr=BF)
        const = dict(BLOCK_M=bm, BLOCK_N=bn, D=d, PRECISION="tf32", FROM_DS=cfg.get("from_ds", False))
        return ra._dq_kernel, {**ptrs, **scal}, const
    ptrs = dict(q_ptr=BF, k_ptr=BF, v_ptr=BF, bias_ptr=BF, first_ptr=I32, last_ptr=I32, valid_ptr=I32, do_ptr=BF, lse_ptr=F32, delta_ptr=F32, dk_ptr=BF, dv_ptr=BF, dbias_ptr=BF)
    const = dict(BLOCK_M=bm, BLOCK_N=bn, D=d, PRECISION="tf32", DBIAS=cfg.get("dbias", True), SPLIT=cfg.get("split", 1), ZEROS=cfg.get("zeros", True), TC5=cfg.get("tc5", False), NODK=cfg.get("nodk", False))
    return ra._dkv_kernel, {**ptrs, **scal}, const


def compile_one(name, cfg, arch, warps, stages, extra=None):
    fn, sig, const = build(name, cfg)
    if extra:
        const.update(extra)
    # every parameter must be listed in signature order; constexprs go by name
    params = [p for p in fn.arg_names]
    signature = {p: ("constexpr" if p in const else sig[p]) for p in params}
    src = ASTSource(fn, signature, constexprs=const)
    target = GPUTarget("cuda", arch, 32)
    return triton.compile(src, target=target, options={"num_warps": warps, "num_stages": stages})


def count(text):
    return {t: len(re.findall(re.escape(t), text)) for t in TAGS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, default=103)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    cases = [
        ("fwd", dict(bm=64, bn=64), 4, 2),
        ("dq", dict(bm=128, bn=64), 8, 2),
        ("dkv", dict(bm=32, bn=128), 8, 3),
    ]
    for name, cfg, warps, stages in cases:
        if args.only and name != args.only:
            continue
        try:
            k = compile_one(name, cfg, args.arch, warps, stages)
        except Exception as ex:
            print(name, "FAILED", type(ex).__name__, str(ex)[:300])
            continue
        ptx = k.asm["ptx"]
        print(name, cfg, count(ptx), "regs/spill:", getattr(k.metadata, "num_regs", "?"), "shared", k.metadata.shared)
        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            for kind in ("ttgir", "ptx"):
                open(os.path.join(args.dump, f"{name}.{kind}"), "w").write(k.asm[kind])


if __name__ == "__main__":
    main()
