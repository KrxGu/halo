#!/usr/bin/env python
"""Offline (no GPU needed): compile the three HALO_ATTN_V2 kernels for sm_103a and print tensor memory columns (limit
512), shared memory and local-memory spill instructions per tile config. ``python scripts/rw_bench/attn_v2_tmem.py [--arch 103]``"""
import argparse
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import relative_attention_v2 as v2

D = 128


def td(r):
    return f"tensordesc<bf16[{r},{D}]>"


def tdb(r, c):
    return f"tensordesc<bf16[{r},{c}]>"


def compile_one(fn, sig, const, arch, warps):
    src = ASTSource(fn, sig, constexprs=const)
    k = triton.compile(src, target=GPUTarget("cuda", arch, 32), options={"num_warps": warps})
    ptx = k.asm["ptx"]
    spills = len(re.findall(r"\b(?:ld|st)\.local", ptx))
    return getattr(k.metadata, "tmem_size", "?"), k.metadata.shared, spills


def fwd(arch, bm, bn, st, warps, ws=True):
    sig = dict(q_desc=td(bm), k_desc=td(bn), v_desc=td(bn), b_desc=tdb(bm, bn), first_ptr="*i32", valid_ptr="*i32", sinks_ptr="*bf16",
               out_ptr="*bf16", lse_ptr="*fp32", length="i32", extent="i32", scale="fp32", heads="i32", group="i32", ring_mask="i32",
               BLOCK_M="constexpr", BLOCK_N="constexpr", D="constexpr", STAGES="constexpr", WS="constexpr")
    const = dict(BLOCK_M=bm, BLOCK_N=bn, D=D, STAGES=st, WS=ws)
    return compile_one(v2._forward_v2_kernel, sig, const, arch, warps)


def dkv(arch, bm, bn, st, warps, ws=True):
    sig = dict(q_desc=td(bm), do_desc=td(bm), k_desc=td(bn), v_desc=td(bn), b_desc=tdb(bm, bn), first_ptr="*i32", last_ptr="*i32",
               valid_ptr="*i32", lse_ptr="*fp32", delta_ptr="*fp32", dk_ptr="*bf16", dv_ptr="*bf16", dbias_ptr="*bf16", length="i32",
               extent="i32", scale="fp32", heads="i32", group="i32", stride_bias_b="i64", stride_bias_h="i64", stride_bias_l="i64",
               ring_mask="i32", BLOCK_M="constexpr", BLOCK_N="constexpr", D="constexpr", STAGES="constexpr", WS="constexpr",
               DBIAS="constexpr")
    const = dict(BLOCK_M=bm, BLOCK_N=bn, D=D, STAGES=st, WS=ws, DBIAS=True)
    return compile_one(v2._dkv_v2_kernel, sig, const, arch, warps)


def dq(arch, bm, bn, st, warps, ws=True):
    sig = dict(ds_desc=tdb(bm, bn), k_desc=td(bn), first_ptr="*i32", valid_ptr="*i32", dq_ptr="*bf16", length="i32", extent="i32",
               scale="fp32", heads="i32", group="i32", ring_mask="i32", BLOCK_M="constexpr", BLOCK_N="constexpr", D="constexpr",
               STAGES="constexpr", WS="constexpr")
    const = dict(BLOCK_M=bm, BLOCK_N=bn, D=D, STAGES=st, WS=ws)
    return compile_one(v2._dq_v2_kernel, sig, const, arch, warps)


def dq_full(arch, bm, bn, st, warps, ws=True):
    sig = dict(q_desc=td(bm), do_desc=td(bm), k_desc=td(bn), v_desc=td(bn), b_desc=tdb(bm, bn), first_ptr="*i32", valid_ptr="*i32",
               lse_ptr="*fp32", delta_ptr="*fp32", dq_ptr="*bf16", length="i32", extent="i32", scale="fp32", heads="i32", group="i32",
               ring_mask="i32", BLOCK_M="constexpr", BLOCK_N="constexpr", D="constexpr", STAGES="constexpr", WS="constexpr")
    const = dict(BLOCK_M=bm, BLOCK_N=bn, D=D, STAGES=st, WS=ws)
    return compile_one(v2._dq_full_v2_kernel, sig, const, arch, warps)


DQF = [(128, 64, 2), (128, 64, 3), (128, 128, 2), (64, 64, 3), (64, 128, 2), (128, 64, 4)]
FWD = [(128, 64, 3), (128, 64, 4), (128, 128, 2), (128, 64, 2)]
DKV = [(64, 128, 2), (64, 64, 2), (64, 64, 3), (128, 64, 2), (32, 128, 2), (64, 128, 1), (32, 64, 3), (128, 128, 2)]
DQ = [(128, 128, 3), (128, 64, 3), (128, 64, 4), (64, 128, 3), (64, 64, 3)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, default=103)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--ws", type=int, default=1)
    a = ap.parse_args()
    for name, fn, cfgs in (("fwd", fwd, FWD), ("dkv", dkv, DKV), ("dq", dq, DQ), ("dq_full", dq_full, DQF)):
        for bm, bn, st in cfgs:
            try:
                tm, sh, sp = fn(a.arch, bm, bn, st, a.warps, bool(a.ws))
                print(f"{name} bm={bm} bn={bn} stages={st}: tmem {tm}{' OVER' if isinstance(tm, int) and tm > 512 else ''} shared {sh} spill_insts {sp}", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"{name} bm={bm} bn={bn} stages={st}: FAILED {type(ex).__name__} {str(ex)[:150]}", flush=True)
