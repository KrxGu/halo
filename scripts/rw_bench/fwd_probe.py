import sys; sys.path.insert(0,'.')
import triton, re
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from halo.kernels import relative_attention_v2 as v2
T="tensordesc<bf16[%d,%d]>"
sig=dict(q_desc=T%(128,128),k_desc=T%(128,128),v_desc=T%(128,128),b_desc=T%(128,128),first_ptr="*i32",valid_ptr="*i32",sinks_ptr="*bf16",out_ptr="*bf16",lse_ptr="*fp32",length="i32",extent="i32",scale="fp32",heads="i32",group="i32",ring_mask="i32",BLOCK_M="constexpr",BLOCK_N="constexpr",D="constexpr",STAGES="constexpr",WS="constexpr")
k=triton.compile(ASTSource(v2._forward_v2_kernel,sig,constexprs=dict(BLOCK_M=128,BLOCK_N=128,D=128,STAGES=3,WS=True)),target=GPUTarget("cuda",103,32),options={"num_warps":4,"num_stages":3})
p=k.asm["ptx"];print({t:len(re.findall(re.escape(t),p)) for t in ("tcgen05.mma","mma.sync","ld.local","st.local","setmaxnreg","cp.async.bulk")},k.metadata.shared)
