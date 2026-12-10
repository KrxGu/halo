import sys, re
sys.path.insert(0, ".")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from halo.kernels import relative_attention_v2 as v2
T = "tensordesc<bf16[%d,%d]>"
TAGS = ("tcgen05.mma", "mma.sync", "ld.local", "st.local", "setmaxnreg")
def go(name, fn, sig, const, w, st):
    try:
        k = triton.compile(ASTSource(fn, sig, constexprs=const), target=GPUTarget("cuda", 103, 32), options={"num_warps": w, "num_stages": st})
        p = k.asm["ptx"]
        print(name, const.get("BLOCK_M"), const.get("BLOCK_N"), st, w, {t: len(re.findall(re.escape(t), p)) for t in TAGS}, k.metadata.shared, flush=True)
    except Exception as e:
        print(name, const, "FAIL", str(e)[:200], flush=True)
for bm, bn, st, w in [(64, 128, 2, 4), (64, 128, 3, 4), (32, 128, 3, 4), (64, 64, 3, 4), (64, 128, 2, 8)]:
    sig = dict(q_desc=T % (bm, 128), do_desc=T % (bm, 128), k_desc=T % (bn, 128), v_desc=T % (bn, 128), b_desc=T % (bm, bn),
               first_ptr="*i32", last_ptr="*i32", valid_ptr="*i32", lse_ptr="*fp32", delta_ptr="*fp32", dk_ptr="*bf16", dv_ptr="*bf16", dbias_ptr="*bf16",
               length="i32", extent="i32", scale="fp32", heads="i32", group="i32", stride_bias_b="i32", stride_bias_h="i32", stride_bias_l="i32", ring_mask="i32",
               BLOCK_M="constexpr", BLOCK_N="constexpr", D="constexpr", STAGES="constexpr", WS="constexpr", DBIAS="constexpr")
    go("dkv", v2._dkv_v2_kernel, sig, dict(BLOCK_M=bm, BLOCK_N=bn, D=128, STAGES=st, WS=True, DBIAS=True), w, st)
for bm, bn, st, w in [(128, 128, 3, 4), (128, 128, 2, 4), (128, 64, 3, 4)]:
    sig = dict(ds_desc=T % (bm, bn), k_desc=T % (bn, 128), first_ptr="*i32", valid_ptr="*i32", dq_ptr="*bf16", length="i32", extent="i32", scale="fp32", heads="i32", group="i32", ring_mask="i32",
               BLOCK_M="constexpr", BLOCK_N="constexpr", D="constexpr", STAGES="constexpr", WS="constexpr")
    go("dq", v2._dq_v2_kernel, sig, dict(BLOCK_M=bm, BLOCK_N=bn, D=128, STAGES=st, WS=True), w, st)
