"""``HALO_ATTN_V2``: Inkling 2's relative attention rebuilt on Blackwell's features through Triton: TMA tensor
descriptors for the queries, keys, values and the skewed relative logits (one aligned tile each, loaded by a producer
warp), 128-row query tiles so every dot runs on tcgen05, and ``tl.range(warp_specialize=True)`` on the key loop on
sm_100/sm_103. The same math as :mod:`halo.kernels.relative_attention` (bf16 operands, fp32 accumulation, base-2
online softmax with the sink joining the normalizer); the sums run in the same key-tile order, so results match the old
kernels up to the dots' internal accumulation order."""

import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.relative_attention import _dbias_zero_tiles

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit(do_not_specialize=["length", "extent"])
def _forward_v2_kernel(
    q_desc, k_desc, v_desc, b_desc, first_ptr, valid_ptr, sinks_ptr, out_ptr, lse_ptr,
    length, extent, scale, heads, group, ring_mask,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr,
):  # fmt: skip
    pid_m, bh = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)  # the longest rows launch first
    batch, head = bh // heads, bh % heads
    kv_row = (batch * (heads // group) + head // group) * length
    q_row = bh * length
    q0 = pid_m * BLOCK_M
    rows = q0 + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    row_ok = rows < length
    q = q_desc.load([q_row + q0, 0])
    first_q = tl.load(first_ptr + batch * length + rows, mask=row_ok, other=length)
    valid_ptr = valid_ptr + batch * length
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    start = tl.load(first_ptr + batch * length + q0) // BLOCK_N * BLOCK_N
    stop = tl.minimum(q0 + BLOCK_M, length)
    qk_scale = scale * _LOG2E
    for kv0 in tl.range(start, stop, BLOCK_N, warp_specialize=WS, num_stages=STAGES):
        k = k_desc.load([kv_row + kv0, 0])
        v = v_desc.load([kv_row + kv0, 0])
        bias = b_desc.load([q_row + q0, kv0 & ring_mask])
        kv_idx = kv0 + tl.arange(0, BLOCK_N)
        scores = tl.dot(q, tl.trans(k)) * qk_scale
        distance = rows[:, None] - kv_idx[None, :]
        ok = tl.load(valid_ptr + kv_idx, mask=kv_idx < length, other=0) > 0
        allowed = (distance >= 0) & (kv_idx[None, :] >= first_q[:, None]) & ok[None, :]
        scores += tl.where(distance < extent, bias.to(tl.float32) * _LOG2E, 0.0)
        scores = tl.where(allowed, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(scores - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    # the sink joins the normalizer: a key of logit ``sink`` that carries no value
    sink = tl.load(sinks_ptr + q_row + rows, mask=row_ok, other=0.0).to(tl.float32) * _LOG2E
    top = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - top)
    total = l_i * alpha + tl.exp2(sink - top)
    out = acc * (alpha / total)[:, None]
    out_at = ((batch * length + rows[:, None]).to(tl.int64) * heads + head) * D + dims[None, :]
    tl.store(out_ptr + out_at, out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])
    tl.store(lse_ptr + q_row + rows, (top + tl.log2(total)) * _LN2, mask=row_ok)


def supported(q: torch.Tensor, skewed: torch.Tensor, block_n: int = 128) -> bool:
    """Whether the v2 forward takes these: bf16/fp16 on CUDA, ``D`` a multiple of 16, a skewed ring of at least the key tile."""
    return (
        q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and skewed.dtype == q.dtype
        and skewed.is_contiguous()
        and skewed.shape[-1] >= block_n
        and q.shape[-1] % 16 == 0
    )


def warp_specialized(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 10


def _config(device: torch.device) -> dict:
    """Tiles per card: a block with over 200 KB of shared memory (B300) takes 128 x 128 tiles, three stages deep."""
    forced = os.environ.get("HALO_ATTN_V2_TILE")  # "block_m,block_n,stages" (benchmarks)
    if forced:
        bm, bn, st = (int(x) for x in forced.split(","))
        return {"block_m": bm, "block_n": bn, "warps": 4, "stages": st}
    if torch.cuda.get_device_properties(device).shared_memory_per_block_optin > 200 * 1024:
        return {
            "block_m": 128,
            "block_n": 64,
            "warps": 4,
            "stages": 2,
        }  # B300: 2.46 ms vs 2.63 (3 stages); 128 x 128 is slower
    return {"block_m": 64, "block_n": 64, "warps": 4, "stages": 2}


def forward_v2(q, k, v, skewed, first, valid, sinks, out, lse, extent, scale, ws=None, **tiles):
    """Run the v2 forward into ``out`` ``[B, L, H, D]`` and ``lse`` ``[B, H, L]``. ``sinks`` ``[B, H, L]``."""
    block_m, block_n, warps, stages = {**_config(q.device), **tiles}.values()
    batch, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    ring = skewed.shape[-1]
    ws = warp_specialized(q.device) if ws is None else ws
    q_desc = TensorDescriptor.from_tensor(q.view(batch * heads * length, dim), [block_m, dim])
    k_desc = TensorDescriptor.from_tensor(k.view(batch * kv_heads * length, dim), [block_n, dim])
    v_desc = TensorDescriptor.from_tensor(v.view(batch * kv_heads * length, dim), [block_n, dim])
    b_desc = TensorDescriptor.from_tensor(skewed.view(batch * heads * length, ring), [block_m, block_n])
    _forward_v2_kernel[(triton.cdiv(length, block_m), batch * heads)](
        q_desc, k_desc, v_desc, b_desc, first, valid, sinks, out, lse,
        length, extent, scale, heads, heads // kv_heads, ring - 1,
        BLOCK_M=block_m, BLOCK_N=block_n, D=dim, STAGES=stages, WS=ws, num_warps=warps, num_stages=stages,
    )  # fmt: skip


@triton.jit(do_not_specialize=["length", "extent"])
def _dkv_v2_kernel(
    q_desc, do_desc, k_desc, v_desc, b_desc, first_ptr, last_ptr, valid_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
    dbias_ptr, length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l, ring_mask,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr,
    DBIAS: tl.constexpr,
):  # fmt: skip
    """The key and value gradients of one key tile and, with ``DBIAS``, the logits' gradient of every pair it reaches,
    written once into ``dbias`` (``length`` a multiple of both tiles, the skewed layout, zeros where a pair within the
    extent is not reached). The tile loops the query tiles of its ``group`` heads with the scores transposed
    (``[BLOCK_N, BLOCK_M]``), so each of the four dots has the key tile for rows."""
    pid_n, bkv = tl.program_id(0), tl.program_id(1)
    kv_heads = heads // group
    batch, kv_head = bkv // kv_heads, bkv % kv_heads
    kv0 = pid_n * BLOCK_N
    kv_idx = kv0 + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, D)
    k = k_desc.load([bkv * length + kv0, 0])
    v = v_desc.load([bkv * length + kv0, 0])
    key_ok = tl.load(valid_ptr + batch * length + kv_idx) > 0
    dk = tl.zeros([BLOCK_N, D], tl.float32)
    dv = tl.zeros([BLOCK_N, D], tl.float32)
    start = kv0 // BLOCK_M * BLOCK_M
    stop = tl.load(last_ptr + batch * length + kv0 + BLOCK_N - 1) + 1
    tiles = (stop - start + BLOCK_M - 1) // BLOCK_M
    qk_scale = scale * _LOG2E
    col = kv0 & ring_mask
    for t in tl.range(0, group * tiles, warp_specialize=WS, num_stages=STAGES):
        head = kv_head * group + t // tiles
        q0 = start + (t % tiles) * BLOCK_M
        q_row = (batch * heads + head) * length
        rows = q0 + tl.arange(0, BLOCK_M)
        q = q_desc.load([q_row + q0, 0])
        do = do_desc.load([batch * length + q0, head * D])
        bias = b_desc.load([q_row + q0, col])
        lse = tl.load(lse_ptr + q_row + rows) * _LOG2E
        delta = tl.load(delta_ptr + (batch * length + rows) * heads + head)
        first_q = tl.load(first_ptr + batch * length + rows)
        scores = tl.dot(k, tl.trans(q)) * qk_scale
        distance = rows[None, :] - kv_idx[:, None]
        allowed = (distance >= 0) & (kv_idx[:, None] >= first_q[None, :]) & key_ok[:, None]
        scores += tl.where(distance < extent, tl.trans(bias).to(tl.float32) * _LOG2E, 0.0)
        p = tl.exp2(tl.where(allowed, scores, float("-inf")) - lse[None, :])
        dv += tl.dot(p.to(do.dtype), do)
        dp = tl.dot(v, tl.trans(do))
        ds = p * (dp - delta[None, :])
        dk += tl.dot(ds.to(q.dtype), q)
        if DBIAS:  # a pair within the extent no query reaches gets the zero a filled copy has
            at = dbias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
            at += rows[None, :].to(tl.int64) * stride_bias_l + (col + tl.arange(0, BLOCK_N))[:, None]
            tl.store(at, ds.to(dbias_ptr.dtype.element_ty), mask=(distance >= 0) & (distance < extent))
    if DBIAS:  # the queries past the last tile (later documents) and the keys before the row get their zeros here
        reach_end = tl.minimum(kv0 + BLOCK_N - 1 + extent, length)
        for g in range(group):
            head = kv_head * group + g
            at = dbias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
            _dbias_zero_tiles((stop + BLOCK_M - 1) // BLOCK_M * BLOCK_M, reach_end, kv0, at, stride_bias_l, length,
                              extent, BLOCK_M, BLOCK_N, 1)  # fmt: skip
            for m in range(pid_n + 1, (extent + BLOCK_N - 1) // BLOCK_N + 1, tl.num_programs(0)):
                kv0_before = -m * BLOCK_N
                _dbias_zero_tiles(0, tl.minimum(kv0_before + BLOCK_N - 1 + extent, length), kv0_before, at,
                                  stride_bias_l, length, extent, BLOCK_M, BLOCK_N, 1)  # fmt: skip
    at = (bkv * length + kv_idx[:, None]).to(tl.int64) * D + dims[None, :]
    tl.store(dk_ptr + at, (dk * scale).to(dk_ptr.dtype.element_ty))
    tl.store(dv_ptr + at, dv.to(dv_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["length", "extent"])
def _dq_v2_kernel(
    ds_desc, k_desc, first_ptr, valid_ptr, dq_ptr, length, extent, scale, heads, group, ring_mask,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr,
):  # fmt: skip
    """The query gradient from the logits' gradient ``ds`` the key-gradient kernel wrote: every pair a query reaches is
    within ``extent`` (a window at most that wide), so no score is computed again."""
    pid_m, bh = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)  # the longest rows launch first
    batch, head = bh // heads, bh % heads
    kv_row = (batch * (heads // group) + head // group) * length
    q_row = bh * length
    q0 = pid_m * BLOCK_M
    rows = q0 + tl.arange(0, BLOCK_M)
    first_q = tl.load(first_ptr + batch * length + rows)
    start = tl.load(first_ptr + batch * length + q0) // BLOCK_N * BLOCK_N
    stop = tl.minimum(q0 + BLOCK_M, length)
    dq = tl.zeros([BLOCK_M, D], tl.float32)
    for kv0 in tl.range(start, stop, BLOCK_N, warp_specialize=WS, num_stages=STAGES):
        k = k_desc.load([kv_row + kv0, 0])
        ds = ds_desc.load([q_row + q0, kv0 & ring_mask])
        kv_idx = kv0 + tl.arange(0, BLOCK_N)
        distance = rows[:, None] - kv_idx[None, :]
        ok = tl.load(valid_ptr + batch * length + kv_idx) > 0
        allowed = (distance >= 0) & (distance < extent) & (kv_idx[None, :] >= first_q[:, None]) & ok[None, :]
        dq = tl.dot(tl.where(allowed, ds, 0.0).to(k.dtype), k, dq)
    dims = tl.arange(0, D)
    tl.store(
        dq_ptr + (q_row + rows[:, None]).to(tl.int64) * D + dims[None, :], (dq * scale).to(dq_ptr.dtype.element_ty)
    )


@triton.jit(do_not_specialize=["length", "extent"])
def _dq_full_v2_kernel(
    q_desc, do_desc, k_desc, v_desc, b_desc, first_ptr, valid_ptr, lse_ptr, delta_ptr, dq_ptr,
    length, extent, scale, heads, group, ring_mask,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr,
):  # fmt: skip
    """The query gradient of a full-attention layer: a query reaches keys beyond the logits' extent, whose ``ds`` the
    key-gradient kernel does not store, so the scores are computed again (the forward's loop with the backward's maths)."""
    pid_m, bh = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)  # the longest rows launch first
    batch, head = bh // heads, bh % heads
    kv_row = (batch * (heads // group) + head // group) * length
    q_row = bh * length
    q0 = pid_m * BLOCK_M
    rows = q0 + tl.arange(0, BLOCK_M)
    q = q_desc.load([q_row + q0, 0])
    do = do_desc.load([batch * length + q0, head * D])
    lse = tl.load(lse_ptr + q_row + rows) * _LOG2E
    delta = tl.load(delta_ptr + (batch * length + rows) * heads + head)
    first_q = tl.load(first_ptr + batch * length + rows)
    start = tl.load(first_ptr + batch * length + q0) // BLOCK_N * BLOCK_N
    stop = tl.minimum(q0 + BLOCK_M, length)
    qk_scale = scale * _LOG2E
    dq = tl.zeros([BLOCK_M, D], tl.float32)
    for kv0 in tl.range(start, stop, BLOCK_N, warp_specialize=WS, num_stages=STAGES):
        k = k_desc.load([kv_row + kv0, 0])
        v = v_desc.load([kv_row + kv0, 0])
        bias = b_desc.load([q_row + q0, kv0 & ring_mask])
        kv_idx = kv0 + tl.arange(0, BLOCK_N)
        scores = tl.dot(q, tl.trans(k)) * qk_scale
        distance = rows[:, None] - kv_idx[None, :]
        ok = tl.load(valid_ptr + batch * length + kv_idx) > 0
        allowed = (distance >= 0) & (kv_idx[None, :] >= first_q[:, None]) & ok[None, :]
        scores += tl.where(distance < extent, bias.to(tl.float32) * _LOG2E, 0.0)
        p = tl.exp2(tl.where(allowed, scores, float("-inf")) - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, dq)
    dims = tl.arange(0, D)
    tl.store(
        dq_ptr + (q_row + rows[:, None]).to(tl.int64) * D + dims[None, :], (dq * scale).to(dq_ptr.dtype.element_ty)
    )


def supported_backward(q, k, skewed, window, extent) -> bool:
    """Whether the v2 backward takes these: the forward's cases, every length a multiple of the 128-row tile (the
    kernels write whole tiles). A window within the logits' extent takes the query-gradient kernel that reads ``ds``;
    a full layer (or a wider window) the one that recomputes the scores."""
    return supported(q, skewed) and q.shape[2] % 128 == 0 and k.dtype == skewed.dtype


def _desc(t, rows, cols, block):
    return TensorDescriptor.from_tensor(t.view(rows, cols), block)


def _backward_config(device: torch.device) -> dict:
    """Tiles per card. The B300's tensor memory is 512 columns: dk and dv hold 128 each, the scores and dp one column per
    query row of the tile, so (64, 128) needs 576 and does not launch; (64, 64) needs exactly 512."""
    cfg = (
        {"dkv": (64, 64, 4, 3), "dq": (128, 128, 4, 3), "dq_full": (128, 64, 4, 3)}
        if torch.cuda.get_device_properties(device).shared_memory_per_block_optin > 200 * 1024
        else {"dkv": (32, 64, 4, 2), "dq": (64, 64, 4, 2), "dq_full": (64, 64, 4, 2)}
    )
    forced = os.environ.get("HALO_ATTN_V2_BWD_TILE")  # "dkv=bm,bn,stages;dq=bm,bn,stages" (benchmarks)
    for part in forced.split(";") if forced else ():
        name, vals = part.split("=")
        bm, bn, st = (int(x) for x in vals.split(","))
        cfg[name] = (bm, bn, 4, st)
    return cfg


def dkv_v2(q, k, v, skewed, first, last, valid, d_out, lse, delta, dk, dv, dbias, extent, scale, ws=None, tile=None):
    batch, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    ring = skewed.shape[-1]
    bm, bn, warps, stages = tile or _backward_config(q.device)["dkv"]
    ws = warp_specialized(q.device) if ws is None else ws
    _dkv_v2_kernel[(length // bn, batch * kv_heads)](
        _desc(q, batch * heads * length, dim, [bm, dim]),
        _desc(d_out, batch * length, heads * dim, [bm, dim]),
        _desc(k, batch * kv_heads * length, dim, [bn, dim]),
        _desc(v, batch * kv_heads * length, dim, [bn, dim]),
        _desc(skewed, batch * heads * length, ring, [bm, bn]),
        first, last, valid, lse, delta, dk, dv, dbias,
        length, extent, scale, heads, heads // kv_heads, *skewed.stride()[:3], ring - 1,
        BLOCK_M=bm, BLOCK_N=bn, D=dim, STAGES=stages, WS=ws, DBIAS=True, num_warps=warps, num_stages=stages,
    )  # fmt: skip


def dq_full_v2(q, k, v, skewed, first, valid, d_out, lse, delta, extent, scale, ws=None, tile=None):
    batch, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    ring = skewed.shape[-1]
    bm, bn, warps, stages = tile or _backward_config(q.device)["dq_full"]
    ws = warp_specialized(q.device) if ws is None else ws
    dq = torch.empty_like(q)
    _dq_full_v2_kernel[(length // bm, batch * heads)](
        _desc(q, batch * heads * length, dim, [bm, dim]), _desc(d_out, batch * length, heads * dim, [bm, dim]),
        _desc(k, batch * kv_heads * length, dim, [bn, dim]), _desc(v, batch * kv_heads * length, dim, [bn, dim]),
        _desc(skewed, batch * heads * length, ring, [bm, bn]), first, valid, lse, delta, dq,
        length, extent, scale, heads, heads // kv_heads, ring - 1,
        BLOCK_M=bm, BLOCK_N=bn, D=dim, STAGES=stages, WS=ws, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return dq


def dq_v2(q, k, ds, first, valid, extent, scale, ws=None, tile=None):
    batch, heads, length, dim = q.shape
    kv_heads = k.shape[1]
    ring = ds.shape[-1]
    bm, bn, warps, stages = tile or _backward_config(q.device)["dq"]
    ws = warp_specialized(q.device) if ws is None else ws
    dq = torch.empty_like(q)
    _dq_v2_kernel[(length // bm, batch * heads)](
        _desc(ds, batch * heads * length, ring, [bm, bn]), _desc(k, batch * kv_heads * length, dim, [bn, dim]),
        first, valid, dq, length, extent, scale, heads, heads // kv_heads, ring - 1,
        BLOCK_M=bm, BLOCK_N=bn, D=dim, STAGES=stages, WS=ws, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return dq
