"""Inkling 2's attention as Triton kernels: causal, windowed and packed-document attention with the compact
``[batch, heads, q_len, rel_extent]`` relative logits added at each score's distance, forward and backward, one launch
per batch. Each query reaches the keys ``first[q] <= key <= q`` whose ``valid`` is set; ``first`` never decreases, so a
query tile's key range and a key tile's query range are read off ``first`` and ``last`` instead of a block mask.

The relative logits are read as a tile whose keys run in reverse, so a row of the tile is contiguous in memory, and a
tile further than ``rel_extent`` from the diagonal reads none. Their gradient is the score gradient, stored where it was
read. Returns the sink-free output and the natural-log normalizer, whose gradient is honored."""

import torch
import triton
import triton.language as tl

_LOG2E = tl.constexpr(1.4426950408889634)
# (query tile, key tile, warps, stages) of the forward and of the backward kernels.
DEFAULT_TILES = {"fwd": (128, 64, 4, 2), "bwd": (64, 64, 4, 2)}
_NO_SPECIALIZE = ["length", "extent", "stride_bias_b", "stride_bias_h", "stride_bias_l", "stride_dbias_b",
                  "stride_dbias_h", "stride_dbias_l"]  # fmt: skip


@triton.jit
def _tile_scores(q, k, rows, kv_idx, first_q, valid_ptr, length, extent, scale, PRECISION: tl.constexpr):
    """``(scores, allowed, bias_mask, distance)`` of a query tile against a key tile whose keys run in reverse
    (``kv_idx`` descending), before the relative logits."""
    kv_ok = kv_idx < length
    valid = tl.load(valid_ptr + kv_idx, mask=kv_ok, other=0)
    allowed = (kv_idx[None, :] <= rows[:, None]) & (kv_idx[None, :] >= first_q[:, None]) & (valid[None, :] > 0)
    allowed = allowed & kv_ok[None, :] & (rows[:, None] < length)
    scores = tl.dot(q, tl.trans(k), input_precision=PRECISION) * scale
    distance = rows[:, None] - kv_idx[None, :]
    return scores, allowed, allowed & (distance >= 0) & (distance < extent), distance


@triton.jit
def _add_bias(scores, bias_mask, rows, distance, bias_ptr, stride_bias_l):
    bias = tl.load(bias_ptr + rows[:, None].to(tl.int64) * stride_bias_l + distance, mask=bias_mask, other=0.0)
    return scores + bias.to(tl.float32)


@triton.jit(do_not_specialize=_NO_SPECIALIZE)
def _forward_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, valid_ptr, out_ptr, lse_ptr,
    length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    pid_m, bh = tl.program_id(0), tl.program_id(1)
    batch, head = bh // heads, bh % heads
    kv_row = (batch * (heads // group) + head // group).to(tl.int64) * length
    q_row = bh.to(tl.int64) * length
    q0 = pid_m * BLOCK_M
    rows = q0 + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    row_ok = rows < length
    q = tl.load(q_ptr + (q_row + rows[:, None]) * D + dims[None, :], mask=row_ok[:, None], other=0.0)
    first_q = tl.load(first_ptr + batch * length + rows, mask=row_ok, other=length)
    bias_bh = bias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    start = tl.load(first_ptr + batch * length + q0) // BLOCK_N * BLOCK_N
    for kv0 in range(start, tl.minimum(q0 + BLOCK_M, length), BLOCK_N):
        kv_idx = kv0 + BLOCK_N - 1 - tl.arange(0, BLOCK_N)
        kv_ok = kv_idx < length
        k = tl.load(k_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(v_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        scores, allowed, bias_mask, distance = _tile_scores(q, k, rows, kv_idx, first_q, valid_ptr + batch * length,
                                                            length, extent, scale, PRECISION)  # fmt: skip
        if q0 - kv0 - BLOCK_N + 1 < extent:
            scores = _add_bias(scores, bias_mask, rows, distance, bias_bh, stride_bias_l)
        scores = tl.where(allowed, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2((scores - m_safe[:, None]) * _LOG2E)
        alpha = tl.exp2((m_i - m_safe) * _LOG2E)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        m_i = m_new
    empty = l_i == 0.0
    out = acc / tl.where(empty, 1.0, l_i)[:, None]
    tl.store(out_ptr + (q_row + rows[:, None]) * D + dims[None, :], out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])
    tl.store(lse_ptr + q_row + rows, tl.where(empty, float("-inf"), m_i + tl.log(tl.where(empty, 1.0, l_i))), mask=row_ok)


@triton.jit(do_not_specialize=_NO_SPECIALIZE)
def _dq_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, valid_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
    length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    pid_m, bh = tl.program_id(0), tl.program_id(1)
    batch, head = bh // heads, bh % heads
    kv_row = (batch * (heads // group) + head // group).to(tl.int64) * length
    q_row = bh.to(tl.int64) * length
    q0 = pid_m * BLOCK_M
    rows = q0 + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    row_ok = rows < length
    q_at = (q_row + rows[:, None]) * D + dims[None, :]
    q = tl.load(q_ptr + q_at, mask=row_ok[:, None], other=0.0)
    do = tl.load(do_ptr + q_at, mask=row_ok[:, None], other=0.0)
    lse = tl.load(lse_ptr + q_row + rows, mask=row_ok, other=0.0)
    lse = tl.where(lse == float("-inf"), 0.0, lse)
    delta = tl.load(delta_ptr + q_row + rows, mask=row_ok, other=0.0)
    first_q = tl.load(first_ptr + batch * length + rows, mask=row_ok, other=length)
    bias_bh = bias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
    dq = tl.zeros([BLOCK_M, D], tl.float32)
    start = tl.load(first_ptr + batch * length + q0) // BLOCK_N * BLOCK_N
    for kv0 in range(start, tl.minimum(q0 + BLOCK_M, length), BLOCK_N):
        kv_idx = kv0 + BLOCK_N - 1 - tl.arange(0, BLOCK_N)
        kv_ok = kv_idx < length
        k = tl.load(k_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(v_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        scores, allowed, bias_mask, distance = _tile_scores(q, k, rows, kv_idx, first_q, valid_ptr + batch * length,
                                                            length, extent, scale, PRECISION)  # fmt: skip
        if q0 - kv0 - BLOCK_N + 1 < extent:
            scores = _add_bias(scores, bias_mask, rows, distance, bias_bh, stride_bias_l)
        p = tl.where(allowed, tl.exp2((scores - lse[:, None]) * _LOG2E), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision=PRECISION)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PRECISION)
    tl.store(dq_ptr + q_at, (dq * scale).to(dq_ptr.dtype.element_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=_NO_SPECIALIZE)
def _dkv_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, last_ptr, valid_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr, dbias_ptr,
    length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l,
    stride_dbias_b, stride_dbias_h, stride_dbias_l,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr, DBIAS: tl.constexpr,
):  # fmt: skip
    pid_n, bkv = tl.program_id(0), tl.program_id(1)
    kv_heads = heads // group
    batch, kv_head = bkv // kv_heads, bkv % kv_heads
    kv_row = bkv.to(tl.int64) * length
    kv0 = pid_n * BLOCK_N
    kv_idx = kv0 + BLOCK_N - 1 - tl.arange(0, BLOCK_N)
    kv_ok = kv_idx < length
    dims = tl.arange(0, D)
    kv_at = (kv_row + kv_idx[:, None]) * D + dims[None, :]
    k = tl.load(k_ptr + kv_at, mask=kv_ok[:, None], other=0.0)
    v = tl.load(v_ptr + kv_at, mask=kv_ok[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, D], tl.float32)
    dv = tl.zeros([BLOCK_N, D], tl.float32)
    stop = tl.load(last_ptr + batch * length + tl.minimum(kv0 + BLOCK_N - 1, length - 1)) + 1
    for g in range(group):
        head = kv_head * group + g
        q_row = (batch * heads + head).to(tl.int64) * length
        bias_bh = bias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
        dbias_bh = dbias_ptr + batch.to(tl.int64) * stride_dbias_b + head.to(tl.int64) * stride_dbias_h
        for q0 in range(kv0 // BLOCK_M * BLOCK_M, stop, BLOCK_M):
            rows = q0 + tl.arange(0, BLOCK_M)
            row_ok = rows < length
            q_at = (q_row + rows[:, None]) * D + dims[None, :]
            q = tl.load(q_ptr + q_at, mask=row_ok[:, None], other=0.0)
            do = tl.load(do_ptr + q_at, mask=row_ok[:, None], other=0.0)
            lse = tl.load(lse_ptr + q_row + rows, mask=row_ok, other=0.0)
            lse = tl.where(lse == float("-inf"), 0.0, lse)
            delta = tl.load(delta_ptr + q_row + rows, mask=row_ok, other=0.0)
            first_q = tl.load(first_ptr + batch * length + rows, mask=row_ok, other=length)
            scores, allowed, bias_mask, distance = _tile_scores(q, k, rows, kv_idx, first_q, valid_ptr + batch * length,
                                                                length, extent, scale, PRECISION)  # fmt: skip
            near = q0 - kv0 - BLOCK_N + 1 < extent
            if near:
                scores = _add_bias(scores, bias_mask, rows, distance, bias_bh, stride_bias_l)
            p = tl.where(allowed, tl.exp2((scores - lse[:, None]) * _LOG2E), 0.0)
            dv += tl.dot(tl.trans(p).to(do.dtype), do, input_precision=PRECISION)
            dp = tl.dot(do, tl.trans(v), input_precision=PRECISION)
            ds = p * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds).to(q.dtype), q, input_precision=PRECISION)
            if DBIAS:
                if near:
                    tl.store(dbias_bh + rows[:, None].to(tl.int64) * stride_dbias_l + distance,
                             ds.to(dbias_ptr.dtype.element_ty), mask=bias_mask)  # fmt: skip
    tl.store(dk_ptr + kv_at, (dk * scale).to(dk_ptr.dtype.element_ty), mask=kv_ok[:, None])
    tl.store(dv_ptr + kv_at, dv.to(dv_ptr.dtype.element_ty), mask=kv_ok[:, None])


def _precision(dtype: torch.dtype) -> str:
    return "ieee" if dtype == torch.float32 else "tf32"


class RelativeAttention(torch.autograd.Function):
    """``q`` ``[B, H, L, D]``, ``k``/``v`` ``[B, KV, L, D]`` contiguous, ``bias`` ``[B, H, L, E]`` with a contiguous last
    axis, ``first``/``last``/``valid`` int32 ``[B, L]``. Returns ``(out, lse)``."""

    @staticmethod
    def forward(ctx, q, k, v, bias, first, last, valid, scale, tiles):
        batch, heads, length, dim = q.shape
        bm, bn, warps, stages = tiles["fwd"]
        out = torch.empty_like(q)
        lse = torch.empty(batch, heads, length, device=q.device, dtype=torch.float32)
        _forward_kernel[(triton.cdiv(length, bm), batch * heads)](
            q, k, v, bias, first, valid, out, lse,
            length, bias.shape[-1], scale, heads, heads // k.shape[1], *bias.stride()[:3],
            BLOCK_M=bm, BLOCK_N=bn, D=dim, PRECISION=_precision(q.dtype), num_warps=warps, num_stages=stages,
        )  # fmt: skip
        ctx.save_for_backward(q, k, v, bias, first, last, valid, out, lse)
        ctx.scale, ctx.tiles = scale, tiles
        return out, lse

    @staticmethod
    def backward(ctx, d_out, d_lse):
        q, k, v, bias, first, last, valid, out, lse = ctx.saved_tensors
        batch, heads, length, dim = q.shape
        group = heads // k.shape[1]
        bm, bn, warps, stages = ctx.tiles["bwd"]
        d_out = d_out.contiguous()
        # d lse/d score is the probability, so the normalizer's cotangent joins the row sum of the output's.
        delta = (d_out.float() * out.float()).sum(-1) - d_lse
        common = dict(BLOCK_M=bm, BLOCK_N=bn, D=dim, PRECISION=_precision(q.dtype), num_warps=warps, num_stages=stages)
        extent, bias_strides = bias.shape[-1], bias.stride()[:3]
        dq = dk = dv = dbias = None
        if ctx.needs_input_grad[0]:
            dq = torch.empty_like(q)
            _dq_kernel[(triton.cdiv(length, bm), batch * heads)](
                q, k, v, bias, first, valid, d_out, lse, delta, dq,
                length, extent, ctx.scale, heads, group, *bias_strides, **common,
            )  # fmt: skip
        if any(ctx.needs_input_grad[1:4]):
            dk, dv = torch.empty_like(k), torch.empty_like(v)
            wants_bias = ctx.needs_input_grad[3]
            dbias = torch.zeros_like(bias) if wants_bias else None
            dbias_strides = dbias.stride()[:3] if wants_bias else (0, 0, 0)
            _dkv_kernel[(triton.cdiv(length, bn), batch * k.shape[1])](
                q, k, v, bias, first, last, valid, d_out, lse, delta, dk, dv, dbias if wants_bias else bias,
                length, extent, ctx.scale, heads, group, *bias_strides, *dbias_strides, **common, DBIAS=wants_bias,
            )  # fmt: skip
        return dq, dk, dv, dbias, None, None, None, None, None
