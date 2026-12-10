import sys, itertools; sys.path.insert(0,'.')
import triton, re
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from halo.kernels import relative_attention_v2 as v2
T="tensordesc<bf16[%d,%d]>"
for bm,bn,st,w in [(128,128,2,4),(128,64,3,4),(128,64,4,4),(128,64,3,8),(64,128,3,4),(128,128,2,8)]:
    sig=dict(q_desc=T%(bm,128),k_desc=T%(bn,128),v_desc=T%(bn,128),b_desc=T%(bm,bn),first_ptr="*i32",valid_ptr="*i32",sinks_ptr="*bf16",out_ptr="*bf16",lse_ptr="*fp32",length="i32",extent="i32",scale="fp32",heads="i32",group="i32",ring_mask="i32",BLOCK_M="constexpr",BLOCK_N="constexpr",D="constexpr",STAGES="constexpr",WS="constexpr")
    try:
        k=triton.compile(ASTSource(v2._forward_v2_kernel,sig,constexprs=dict(BLOCK_M=bm,BLOCK_N=bn,D=128,STAGES=st,WS=True)),target=GPUTarget("cuda",103,32),options={"num_warps":w,"num_stages":st})
        p=k.asm["ptx"];print(bm,bn,st,w,{t:len(re.findall(re.escape(t),p)) for t in ("tcgen05.mma","mma.sync","ld.local","st.local")},k.metadata.shared,flush=True)
    except Exception as e: print(bm,bn,st,w,"FAIL",str(e)[:150],flush=True)
