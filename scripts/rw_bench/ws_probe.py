#!/usr/bin/env python
"""Offline probe: does a TMA + tl.range(warp_specialize=True) attention loop compile for sm_100 / sm_103a, and what does
the PTX hold? ``python scripts/rw_bench/ws_probe.py [--arch 103] [--ws 1] [--bm 128] [--bn 128] [--warps 4]``"""
import argparse
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401

TAGS = ("tcgen05.mma", "tcgen05.ld", "tcgen05.st", "mma.sync", "wgmma", "cp.async.bulk", "ld.local", "st.local", "setmaxnreg", "mbarrier")


@triton.jit
def fwd(q_desc, k_desc, v_desc, o_ptr, length, BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, WS: tl.constexpr, STAGES: tl.constexpr):
    pid, bh = tl.program_id(0), tl.program_id(1)
    row0 = bh * length
    q0 = pid * BM
    q = q_desc.load([row0 + q0, 0])
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    rows = q0 + tl.arange(0, BM)
    hi = tl.minimum(q0 + BM, length)
    for kv0 in tl.range(0, hi, BN, warp_specialize=WS, num_stages=STAGES):
        k = k_desc.load([row0 + kv0, 0])
        v = v_desc.load([row0 + kv0, 0])
        s = tl.dot(q, tl.trans(k)) * 0.1
        cols = kv0 + tl.arange(0, BN)
        s = tl.where(rows[:, None] >= cols[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    dims = tl.arange(0, D)
    tl.store(o_ptr + (row0 + rows[:, None]) * D + dims[None, :], out.to(tl.bfloat16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, default=103)
    ap.add_argument("--ws", type=int, default=1)
    ap.add_argument("--bm", type=int, default=128)
    ap.add_argument("--bn", type=int, default=128)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--stages", type=int, default=3)
    a = ap.parse_args()
    d = 128
    desc = f"tensordesc<bf16[{a.bm},{d}]>"
    sig = dict(q_desc=f"tensordesc<bf16[{a.bm},{d}]>", k_desc=f"tensordesc<bf16[{a.bn},{d}]>", v_desc=f"tensordesc<bf16[{a.bn},{d}]>",
               o_ptr="*bf16", length="i32", BM=("constexpr"), BN="constexpr", D="constexpr", WS="constexpr", STAGES="constexpr")
    const = dict(BM=a.bm, BN=a.bn, D=d, WS=bool(a.ws), STAGES=a.stages)
    src = ASTSource(fwd, sig, constexprs=const)
    k = triton.compile(src, target=GPUTarget("cuda", a.arch, 32), options={"num_warps": a.warps, "num_stages": a.stages})
    ptx = k.asm["ptx"]
    print({t: len(re.findall(re.escape(t), ptx)) for t in TAGS}, "shared", k.metadata.shared, "regs", getattr(k.metadata, "num_regs", "?"))


main()
