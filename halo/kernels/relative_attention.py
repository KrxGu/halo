"""Inkling 2's attention as Triton kernels, forward and backward: causal, windowed and packed-document attention (a query
reaches ``first[q] <= key <= q``, ``first`` never decreasing) with the compact ``[batch, heads, q_len, rel_extent]``
relative logits added at each score's distance, read from a skewed copy (key ``j`` of row ``i`` at column ``j % ring``)
so a tile's logits are aligned. A tile every query reaches skips the mask, one past ``rel_extent`` the logits. Each
row's sink joins its softmax as a key without a value; scores run in base 2."""

import functools

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_int

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
# (query tile, key tile, warps, stages) of the forward, query-gradient and key-gradient kernels, sized for a card that
# gives a block about 100 KB of shared memory (RTX 50 series).
DEFAULT_TILES = {"fwd": (128, 64, 8, 2), "fwd_v2": (128, 64, 8, 2), "dq": (64, 64, 8, 2), "dkv": (16, 64, 4, 2)}
# The tiles of a card that gives a block over 200 KB (H100, H200, B200). On one B200 the wider key-gradient tile runs
# Inkling-2-Mini's attention forward and backward 1.4x to 1.6x faster at 1k to 16k tokens, with the same results. The
# branch-free forward (``fwd_v2``) on its narrower query tile ran 1.17x to 1.42x the old forward at 1k to 32k tokens.
WIDE_TILES = {"fwd": (128, 64, 8, 2), "fwd_v2": (64, 64, 4, 2), "dq": (128, 64, 8, 2), "dkv": (32, 128, 8, 3)}
_WIDE_SHARED_MEMORY = 200 * 1024
_NO_SPECIALIZE = ["length", "extent"]


@triton.jit
def _skew_kernel(src_ptr, dst_ptr, length, heads, n_src, n_dst, ring, src_b, src_h, src_l, dst_b, dst_h, dst_l,
                 ROWS: tl.constexpr, COLS: tl.constexpr):  # fmt: skip
    """``dst[i, c] = src[i, (i - c) % ring]`` for ``c < n_dst`` (0 where that is past ``n_src``): from the logits by
    distance to the skewed copy by key, and, the map being its own inverse, back."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    batch, head = tl.program_id(1) // heads, tl.program_id(1) % heads
    src_ptr += batch.to(tl.int64) * src_b + head.to(tl.int64) * src_h + rows[:, None].to(tl.int64) * src_l
    dst_ptr += batch.to(tl.int64) * dst_b + head.to(tl.int64) * dst_h + rows[:, None].to(tl.int64) * dst_l
    for c0 in range(0, n_dst, COLS):
        cols = c0 + tl.arange(0, COLS)[None, :]
        at = (rows[:, None] - cols) & (ring - 1)
        live = (rows[:, None] < length) & (cols < n_dst)
        tl.store(dst_ptr + cols, tl.load(src_ptr + at, mask=live & (at < n_src), other=0.0), mask=live)


@triton.jit(do_not_specialize=["length"])
def _logits_kernel(states_ptr, table_ptr, out_ptr, length, heads, ring, R: tl.constexpr, HEADS: tl.constexpr,
                   COLS: tl.constexpr, PRECISION: tl.constexpr):  # fmt: skip
    """One program a token: ``out[b, h, i, c] = sum_r states[b, i, h, r] * proj[r, (i - c) % ring]`` (0 where that is
    past the extent), the logits by distance already in the skewed layout. ``table[r, t]`` is ``proj[r, -t % ring]``
    twice over, so a token's columns are one run of it from ``ring - i % ring``."""
    token = tl.program_id(0)
    batch, i = token // length, token % length
    hs, rs = tl.arange(0, HEADS), tl.arange(0, R)
    live = (hs < heads)[:, None]
    states = tl.load(states_ptr + (token.to(tl.int64) * heads + hs[:, None]) * R + rs[None, :], mask=live, other=0.0)
    shift = ring - (i & (ring - 1))
    out_row = out_ptr + (batch * heads + hs[:, None]).to(tl.int64) * length * ring + i.to(tl.int64) * ring
    for c0 in range(0, ring, COLS):
        cols = c0 + tl.arange(0, COLS)[None, :]
        table = tl.load(table_ptr + rs[:, None] * (2 * ring) + cols + shift)
        logits = tl.dot(states, table, input_precision=PRECISION)
        tl.store(out_row + cols, logits.to(out_ptr.dtype.element_ty), mask=live)


@triton.jit(do_not_specialize=["length"])
def _logits_grad_kernel(grad_ptr, table_ptr, out_ptr, length, heads, ring, extent, R: tl.constexpr,
                        HEADS: tl.constexpr, COLS: tl.constexpr, PRECISION: tl.constexpr):  # fmt: skip
    """The gradient of :func:`_logits_kernel` by its states, ``out[b, i, h, r] = sum_c grad[b, h, i, c] * proj[r,
    (i - c) % ring]``, from the skewed gradient the key-gradient kernel writes: no unskew copy, no matmul. Columns at a
    distance past ``extent`` (where ``proj`` is 0) are read as 0, so the gradient need not hold anything there."""
    token = tl.program_id(0)
    batch, i = token // length, token % length
    hs, rs = tl.arange(0, HEADS), tl.arange(0, R)
    live = (hs < heads)[:, None]
    shift = ring - (i & (ring - 1))
    grad_row = grad_ptr + (batch * heads + hs[:, None]).to(tl.int64) * length * ring + i.to(tl.int64) * ring
    acc = tl.zeros([HEADS, R], tl.float32)
    for c0 in range(0, ring, COLS):
        cols = c0 + tl.arange(0, COLS)[None, :]
        near = ((i - cols) & (ring - 1)) < extent
        grad = tl.load(grad_row + cols, mask=live & near, other=0.0)
        table = tl.load(table_ptr + rs[:, None] * (2 * ring) + cols + shift)
        acc = tl.dot(grad, tl.trans(table), acc, input_precision=PRECISION)
    out_at = (token.to(tl.int64) * heads + hs[:, None]) * R + rs[None, :]
    tl.store(out_ptr + out_at, acc.to(out_ptr.dtype.element_ty), mask=live)


@triton.jit
def _logits_fast_kernel(states_ptr, table_ptr, out_ptr, tokens, length, heads, ring, R: tl.constexpr,
                        HEADS: tl.constexpr, COLS: tl.constexpr, TOK: tl.constexpr, PRECISION: tl.constexpr):  # fmt: skip
    """:func:`_logits_kernel` with ``TOK`` tokens a program, and the table read aligned: ``table`` is ``[8, R, 2 * ring]``,
    copy ``a`` the plain table moved ``a`` columns left, so a token's run (from ``shift``) starts at a multiple of 8 in
    copy ``shift % 8`` and its loads are 16-byte vectors. The same products in the same order: bit-equal."""
    hs, rs = tl.arange(0, HEADS), tl.arange(0, R)
    live = (hs < heads)[:, None]
    for t in range(TOK):
        token = tl.program_id(0) * TOK + t
        batch, i = token // length, token % length
        states = tl.load(states_ptr + (token.to(tl.int64) * heads + hs[:, None]) * R + rs[None, :],
                         mask=live & (token < tokens), other=0.0)  # fmt: skip
        shift = ring - (i & (ring - 1))
        base = tl.multiple_of(shift - (shift & 7), 8)
        table_row = table_ptr + (shift & 7).to(tl.int64) * R * 2 * ring + rs[:, None] * (2 * ring) + base
        out_row = out_ptr + (batch * heads + hs[:, None]).to(tl.int64) * length * ring + i.to(tl.int64) * ring
        for c0 in range(0, ring, COLS):
            cols = c0 + tl.arange(0, COLS)[None, :]
            table = tl.load(table_row + cols)
            logits = tl.dot(states, table, input_precision=PRECISION)
            tl.store(out_row + cols, logits.to(out_ptr.dtype.element_ty), mask=live & (token < tokens))


@triton.jit
def _logits_grad_fast_kernel(grad_ptr, table_ptr, out_ptr, tokens, length, heads, ring, extent, R: tl.constexpr,
                             HEADS: tl.constexpr, COLS: tl.constexpr, TOK: tl.constexpr,
                             PRECISION: tl.constexpr):  # fmt: skip
    """:func:`_logits_grad_kernel` with ``TOK`` tokens a program and the aligned table of :func:`_logits_fast_kernel`."""
    hs, rs = tl.arange(0, HEADS), tl.arange(0, R)
    live = (hs < heads)[:, None]
    for t in range(TOK):
        token = tl.program_id(0) * TOK + t
        batch, i = token // length, token % length
        ok = live & (token < tokens)
        shift = ring - (i & (ring - 1))
        base = tl.multiple_of(shift - (shift & 7), 8)
        table_row = table_ptr + (shift & 7).to(tl.int64) * R * 2 * ring + rs[:, None] * (2 * ring) + base
        grad_row = grad_ptr + (batch * heads + hs[:, None]).to(tl.int64) * length * ring + i.to(tl.int64) * ring
        acc = tl.zeros([HEADS, R], tl.float32)
        for c0 in range(0, ring, COLS):
            cols = c0 + tl.arange(0, COLS)[None, :]
            near = ((i - cols) & (ring - 1)) < extent
            grad = tl.load(grad_row + cols, mask=ok & near, other=0.0)
            table = tl.load(table_row + cols)
            acc = tl.dot(grad, tl.trans(table), acc, input_precision=PRECISION)
        out_at = (token.to(tl.int64) * heads + hs[:, None]) * R + rs[None, :]
        tl.store(out_ptr + out_at, acc.to(out_ptr.dtype.element_ty), mask=ok)


@triton.jit
def _ring_at(bias_bh, rows, kv0, stride_bias_l, BLOCK_N: tl.constexpr):
    """Where a key tile's logits sit in the skewed copy: row ``i``, columns ``kv0 % ring`` on, side by side."""
    col = tl.multiple_of(kv0 & (stride_bias_l - 1), BLOCK_N) + tl.arange(0, BLOCK_N)
    return bias_bh + rows[:, None].to(tl.int64) * stride_bias_l + col[None, :]


@triton.jit
def _scores(q, k, rows, kv_idx, first_q, valid_ptr, bias_bh, stride_bias_l, length, extent, qk_scale, q0, kv0,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, PRECISION: tl.constexpr, MASKED: tl.constexpr):  # fmt: skip
    """``(scores, bias_mask)`` of a query tile against the key tile at ``kv0``: base-2 scores with the relative logits,
    -inf where a query cannot reach the key. A tile that is not ``MASKED`` is reached by every query, whole inside the
    row; the logits of one wholly inside ``extent`` load without a mask."""
    scores = tl.dot(q, tl.trans(k), input_precision=PRECISION) * qk_scale
    distance = rows[:, None] - kv_idx[None, :]
    valid = tl.load(valid_ptr + kv_idx, mask=kv_idx < length, other=0) > 0
    bias_mask = distance < extent
    allowed = valid[None, :]
    if MASKED:
        allowed = (distance >= 0) & (kv_idx[None, :] >= first_q[:, None]) & allowed
        bias_mask = bias_mask & allowed
    if q0 - kv0 - BLOCK_N + 1 < extent:
        at = _ring_at(bias_bh, rows, kv0, stride_bias_l, BLOCK_N)
        if MASKED:
            bias = tl.load(at, mask=bias_mask, other=0.0)
        elif q0 + BLOCK_M - 1 - kv0 < extent:
            bias = tl.load(at)
        else:
            bias = tl.load(at, mask=bias_mask, other=0.0)
        scores += bias.to(tl.float32) * _LOG2E
    return tl.where(allowed, scores, float("-inf")), bias_mask


@triton.jit
def _key_ranges(first_ptr, q0, length, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Key-tile starts of a query tile: masked ``[start, a)``, clean ``[a, b)``, masked ``[max(b, start), stop)``."""
    start = tl.load(first_ptr + q0) // BLOCK_N * BLOCK_N
    top = tl.load(first_ptr + tl.minimum(q0 + BLOCK_M, length) - 1)
    clean_end = tl.where(q0 + BLOCK_M <= length, (q0 + 1) // BLOCK_N * BLOCK_N, 0)
    clean_start = tl.minimum((top + BLOCK_N - 1) // BLOCK_N * BLOCK_N, clean_end)
    return start, clean_start, clean_end, tl.minimum(q0 + BLOCK_M, length)


@triton.jit
def _forward_tiles(lo, hi, m_i, l_i, acc, q, k_ptr, v_ptr, kv_row, rows, first_q, valid_ptr, bias_bh, stride_bias_l,
                   length, extent, qk_scale, q0, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
                   PRECISION: tl.constexpr, MASKED: tl.constexpr, BIAS: tl.constexpr = -1):  # fmt: skip
    """The online softmax over key tiles ``[lo, hi)``. ``BIAS`` -1 reads the logits as :func:`_scores` does, behind
    branches on the tile's distance; 1 reads them in every tile with one masked load and no branch, which the loop's
    pipeline can prefetch, and 0 reads none (the caller keeps such tiles wholly past ``extent``). The scores are the
    same bits either way."""
    dims = tl.arange(0, D)
    for kv0 in range(lo, hi, BLOCK_N):
        kv_idx = kv0 + tl.arange(0, BLOCK_N)
        kv_ok = kv_idx < length
        k = tl.load(k_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(v_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        if BIAS == -1:
            scores, _ = _scores(q, k, rows, kv_idx, first_q, valid_ptr, bias_bh, stride_bias_l, length, extent,
                                qk_scale, q0, kv0, BLOCK_M, BLOCK_N, PRECISION, MASKED)  # fmt: skip
        else:
            scores = tl.dot(q, tl.trans(k), input_precision=PRECISION) * qk_scale
            distance = rows[:, None] - kv_idx[None, :]
            allowed = (tl.load(valid_ptr + kv_idx, mask=kv_ok, other=0) > 0)[None, :]
            if MASKED:
                allowed = (distance >= 0) & (kv_idx[None, :] >= first_q[:, None]) & allowed
            if BIAS == 1:
                bias_mask = (distance < extent) & allowed if MASKED else distance < extent
                bias = tl.load(_ring_at(bias_bh, rows, kv0, stride_bias_l, BLOCK_N), mask=bias_mask, other=0.0)
                scores += bias.to(tl.float32) * _LOG2E
            scores = tl.where(allowed, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(scores - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PRECISION)
        m_i = m_new
    return m_i, l_i, acc


@triton.jit(do_not_specialize=_NO_SPECIALIZE)
def _forward_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, valid_ptr, sinks_ptr, out_ptr, lse_ptr,
    length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr, BRANCHLESS: tl.constexpr,
):  # fmt: skip
    pid_m, bh = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)  # the longest rows launch first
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
    start, a, b, stop = _key_ranges(first_ptr + batch * length, q0, length, BLOCK_M, BLOCK_N)
    args = (q, k_ptr, v_ptr, kv_row, rows, first_q, valid_ptr + batch * length, bias_bh, stride_bias_l, length, extent,
            scale * _LOG2E, q0)  # fmt: skip
    if BRANCHLESS:  # the clean range in two: tiles wholly past ``extent`` read no logits, the nearer ones all do
        near = (tl.maximum(q0 - extent - BLOCK_N + 2, 0) + BLOCK_N - 1) // BLOCK_N * BLOCK_N
        near = tl.minimum(tl.maximum(near, a), b)
        m_i, l_i, acc = _forward_tiles(start, a, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, True, 1)
        m_i, l_i, acc = _forward_tiles(a, near, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, False, 0)
        m_i, l_i, acc = _forward_tiles(near, b, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, False, 1)
        m_i, l_i, acc = _forward_tiles(
            tl.maximum(b, start), stop, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, True, 1
        )
    else:
        m_i, l_i, acc = _forward_tiles(start, a, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, True)
        m_i, l_i, acc = _forward_tiles(a, b, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, False)
        m_i, l_i, acc = _forward_tiles(
            tl.maximum(b, start), stop, m_i, l_i, acc, *args, BLOCK_M, BLOCK_N, D, PRECISION, True
        )
    # the sink joins the normalizer: a key of logit ``sink`` that carries no value
    sink = tl.load(sinks_ptr + q_row + rows, mask=row_ok, other=0.0).to(tl.float32) * _LOG2E
    top = tl.maximum(m_i, sink)
    alpha = tl.exp2(m_i - top)
    total = l_i * alpha + tl.exp2(sink - top)
    out = acc * (alpha / total)[:, None]
    out_at = ((batch * length + rows[:, None]).to(tl.int64) * heads + head) * D + dims[None, :]
    tl.store(out_ptr + out_at, out.to(out_ptr.dtype.element_ty), mask=row_ok[:, None])
    tl.store(lse_ptr + q_row + rows, (top + tl.log2(total)) * _LN2, mask=row_ok)


@triton.jit
def _dq_tiles(lo, hi, dq, q, do, lse, delta, k_ptr, v_ptr, kv_row, rows, first_q, valid_ptr, bias_bh, stride_bias_l,
              length, extent, qk_scale, q0, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
              PRECISION: tl.constexpr, MASKED: tl.constexpr):  # fmt: skip
    dims = tl.arange(0, D)
    for kv0 in range(lo, hi, BLOCK_N):
        kv_idx = kv0 + tl.arange(0, BLOCK_N)
        kv_ok = kv_idx < length
        k = tl.load(k_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(v_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        scores, _ = _scores(q, k, rows, kv_idx, first_q, valid_ptr, bias_bh, stride_bias_l, length, extent, qk_scale,
                            q0, kv0, BLOCK_M, BLOCK_N, PRECISION, MASKED)  # fmt: skip
        p = tl.exp2(scores - lse[:, None])
        dp = tl.dot(do, tl.trans(v), input_precision=PRECISION)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PRECISION)
    return dq


@triton.jit
def _dq_from_ds_tiles(lo, hi, dq, k_ptr, kv_row, rows, first_q, valid_ptr, dbias_bh, stride_bias_l, length,
                      extent, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr,
                      MASKED: tl.constexpr):  # fmt: skip
    """:func:`_dq_tiles` over key tiles each reachable pair of which is within ``extent``, reading ``ds`` from the
    logits' gradient the key-gradient kernel wrote instead of computing it again; unreached pairs (unwritten there)
    count 0, as their ``p`` of 0 makes them."""
    dims = tl.arange(0, D)
    for kv0 in range(lo, hi, BLOCK_N):
        kv_idx = kv0 + tl.arange(0, BLOCK_N)
        kv_ok = kv_idx < length
        k = tl.load(k_ptr + (kv_row + kv_idx[:, None]) * D + dims[None, :], mask=kv_ok[:, None], other=0.0)
        allowed = (tl.load(valid_ptr + kv_idx, mask=kv_ok, other=0) > 0)[None, :]
        if MASKED:
            distance = rows[:, None] - kv_idx[None, :]
            allowed = (distance >= 0) & (distance < extent) & (kv_idx[None, :] >= first_q[:, None]) & allowed
        ds = tl.load(_ring_at(dbias_bh, rows, kv0, stride_bias_l, BLOCK_N), mask=allowed, other=0.0)
        dq += tl.dot(ds.to(k.dtype), k, input_precision=PRECISION)
    return dq


@triton.jit
def _dq_range(lo, hi, dq, q, do, lse, delta, k_ptr, v_ptr, kv_row, rows, first_q, valid_ptr, bias_bh, dbias_bh,
              stride_bias_l, length, extent, qk_scale, q0, near_all, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              D: tl.constexpr, PRECISION: tl.constexpr, MASKED: tl.constexpr, FROM_DS: tl.constexpr):  # fmt: skip
    """The key tiles ``[lo, hi)`` in order: under ``FROM_DS`` those every reachable pair of which is within ``extent``
    (all, when ``near_all``) take ``ds`` from the logits' gradient, the ones before them compute it."""
    split = hi
    if FROM_DS:
        # the first key tile at or past ``q0 + BLOCK_M - extent`` has every pair within ``extent``
        near = lo + tl.maximum(q0 + BLOCK_M - extent - lo + BLOCK_N - 1, 0) // BLOCK_N * BLOCK_N
        split = tl.minimum(tl.where(near_all, lo, near), hi)
    dq = _dq_tiles(lo, split, dq, q, do, lse, delta, k_ptr, v_ptr, kv_row, rows, first_q, valid_ptr, bias_bh,
                   stride_bias_l, length, extent, qk_scale, q0, BLOCK_M, BLOCK_N, D, PRECISION, MASKED)  # fmt: skip
    if FROM_DS:
        dq = _dq_from_ds_tiles(split, hi, dq, k_ptr, kv_row, rows, first_q, valid_ptr, dbias_bh, stride_bias_l,
                               length, extent, BLOCK_N, D, PRECISION, MASKED)  # fmt: skip
    return dq


@triton.jit(do_not_specialize=_NO_SPECIALIZE)
def _dq_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, valid_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr, dbias_ptr,
    length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr, FROM_DS: tl.constexpr,
):  # fmt: skip
    pid_m, bh = tl.num_programs(0) - 1 - tl.program_id(0), tl.program_id(1)  # the longest rows launch first
    batch, head = bh // heads, bh % heads
    kv_row = (batch * (heads // group) + head // group).to(tl.int64) * length
    q_row = bh.to(tl.int64) * length
    q0 = pid_m * BLOCK_M
    rows = q0 + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    row_ok = rows < length
    q_at = (q_row + rows[:, None]) * D + dims[None, :]
    q = tl.load(q_ptr + q_at, mask=row_ok[:, None], other=0.0)
    do_at = ((batch * length + rows[:, None]).to(tl.int64) * heads + head) * D + dims[None, :]
    do = tl.load(do_ptr + do_at, mask=row_ok[:, None], other=0.0)
    lse = tl.load(lse_ptr + q_row + rows, mask=row_ok, other=0.0) * _LOG2E
    delta = tl.load(delta_ptr + (batch * length + rows).to(tl.int64) * heads + head, mask=row_ok, other=0.0)
    first_q = tl.load(first_ptr + batch * length + rows, mask=row_ok, other=length)
    bias_bh = bias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
    dbias_bh = dbias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
    dq = tl.zeros([BLOCK_M, D], tl.float32)
    start, a, b, stop = _key_ranges(first_ptr + batch * length, q0, length, BLOCK_M, BLOCK_N)
    # every query of the tile reaches no further back than ``extent`` (a window within it, or short documents)
    near_all = tl.max(tl.where(row_ok, rows - first_q, 0)) < extent
    args = (k_ptr, v_ptr, kv_row, rows, first_q, valid_ptr + batch * length, bias_bh, dbias_bh, stride_bias_l, length,
            extent, scale * _LOG2E, q0, near_all)  # fmt: skip
    dq = _dq_range(start, a, dq, q, do, lse, delta, *args, BLOCK_M, BLOCK_N, D, PRECISION, True, FROM_DS)
    dq = _dq_range(a, b, dq, q, do, lse, delta, *args, BLOCK_M, BLOCK_N, D, PRECISION, False, FROM_DS)
    dq = _dq_range(tl.maximum(b, start), stop, dq, q, do, lse, delta, *args, BLOCK_M, BLOCK_N, D, PRECISION, True,
                   FROM_DS)  # fmt: skip
    tl.store(dq_ptr + q_at, (dq * scale).to(dq_ptr.dtype.element_ty), mask=row_ok[:, None])


@triton.jit
def _dkv_tiles(lo, hi, dk, dv, k, v, kv_idx, kv0, q_ptr, do_ptr, lse_ptr, delta_ptr, q_row, heads, first_ptr, valid_ptr,
               bias_bh, dbias_bh, stride_bias_l, length, extent, qk_scale,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr,
               DBIAS: tl.constexpr, MASKED: tl.constexpr, SPLIT: tl.constexpr, ZEROS: tl.constexpr):  # fmt: skip
    dims = tl.arange(0, D)
    first = lo
    if SPLIT > 1:  # this program takes every SPLIT-th query tile
        first = lo + tl.program_id(2) * BLOCK_M
    for q0 in range(first, hi, BLOCK_M * SPLIT):
        rows = q0 + tl.arange(0, BLOCK_M)
        row_ok = rows < length
        q_at = (q_row + rows[:, None]) * D + dims[None, :]
        q = tl.load(q_ptr + q_at, mask=row_ok[:, None], other=0.0)
        do = tl.load(
            do_ptr + rows[:, None].to(tl.int64) * (heads * D) + dims[None, :], mask=row_ok[:, None], other=0.0
        )
        lse = tl.load(lse_ptr + q_row + rows, mask=row_ok, other=0.0) * _LOG2E
        delta = tl.load(delta_ptr + rows.to(tl.int64) * heads, mask=row_ok, other=0.0)
        first_q = tl.load(first_ptr + rows, mask=row_ok, other=length)
        scores, bias_mask = _scores(q, k, rows, kv_idx, first_q, valid_ptr, bias_bh, stride_bias_l, length, extent,
                                    qk_scale, q0, kv0, BLOCK_M, BLOCK_N, PRECISION, MASKED)  # fmt: skip
        p = tl.exp2(scores - lse[:, None])
        dv += tl.dot(tl.trans(p).to(do.dtype), do, input_precision=PRECISION)
        dp = tl.dot(do, tl.trans(v), input_precision=PRECISION)
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds).to(q.dtype), q, input_precision=PRECISION)
        if DBIAS and q0 - kv0 - BLOCK_N + 1 < extent:
            at = _ring_at(dbias_bh, rows, kv0, stride_bias_l, BLOCK_N)
            if MASKED and ZEROS:  # a query that cannot reach a key within the extent gets the 0 a filled copy has
                distance = rows[:, None] - kv_idx[None, :]
                near = (distance >= 0) & (distance < extent) & row_ok[:, None]
                tl.store(at, tl.where(bias_mask, ds, 0.0).to(dbias_bh.dtype.element_ty), mask=near)
            elif MASKED or q0 + BLOCK_M - 1 - kv0 >= extent:
                tl.store(at, ds.to(dbias_bh.dtype.element_ty), mask=bias_mask)
            else:
                tl.store(at, ds.to(dbias_bh.dtype.element_ty))
    return dk, dv


@triton.jit
def _dbias_zero_tiles(lo, hi, kv0, dbias_bh, stride_bias_l, length, extent, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr, SPLIT: tl.constexpr):  # fmt: skip
    """Zeros where the key tile at ``kv0`` (negative for the keys before the row) sits within ``extent`` of the queries
    ``[lo, hi)``, none of which reaches it."""
    kv_idx = kv0 + tl.arange(0, BLOCK_N)
    first = lo
    if SPLIT > 1:
        first = lo + tl.program_id(2) * BLOCK_M
    for q0 in range(first, hi, BLOCK_M * SPLIT):
        rows = q0 + tl.arange(0, BLOCK_M)
        distance = rows[:, None] - kv_idx[None, :]
        near = (distance >= 0) & (distance < extent) & (rows < hi)[:, None]
        at = _ring_at(dbias_bh, rows, kv0, stride_bias_l, BLOCK_N)
        tl.store(at, tl.zeros([BLOCK_M, BLOCK_N], dbias_bh.dtype.element_ty), mask=near)


@triton.jit(do_not_specialize=_NO_SPECIALIZE)
def _dkv_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, first_ptr, last_ptr, valid_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr, dbias_ptr,
    length, extent, scale, heads, group, stride_bias_b, stride_bias_h, stride_bias_l,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, PRECISION: tl.constexpr, DBIAS: tl.constexpr,
    SPLIT: tl.constexpr, ZEROS: tl.constexpr,
):  # fmt: skip
    pid_n, bkv = tl.program_id(0), tl.program_id(1)
    kv_heads = heads // group
    batch, kv_head = bkv // kv_heads, bkv % kv_heads
    kv_row = bkv.to(tl.int64) * length
    kv0 = pid_n * BLOCK_N
    kv_idx = kv0 + tl.arange(0, BLOCK_N)
    kv_ok = kv_idx < length
    dims = tl.arange(0, D)
    kv_at = (kv_row + kv_idx[:, None]) * D + dims[None, :]
    k = tl.load(k_ptr + kv_at, mask=kv_ok[:, None], other=0.0)
    v = tl.load(v_ptr + kv_at, mask=kv_ok[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, D], tl.float32)
    dv = tl.zeros([BLOCK_N, D], tl.float32)
    start = kv0 // BLOCK_M * BLOCK_M
    stop = tl.load(last_ptr + batch * length + tl.minimum(kv0 + BLOCK_N - 1, length - 1)) + 1
    # query tiles every query of which is past every key of the tile and reaches the tile's first key
    clean_end = tl.where(
        kv0 + BLOCK_N <= length, (tl.load(last_ptr + batch * length + kv0) + 1) // BLOCK_M * BLOCK_M, 0
    )
    a = tl.minimum((kv0 + BLOCK_N - 1 + BLOCK_M - 1) // BLOCK_M * BLOCK_M, clean_end)
    b = tl.maximum(clean_end, start)
    for g in range(group):
        head = kv_head * group + g
        q_row = (batch * heads + head).to(tl.int64) * length
        bias_bh = bias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
        dbias_bh = dbias_ptr + batch.to(tl.int64) * stride_bias_b + head.to(tl.int64) * stride_bias_h
        args = (k, v, kv_idx, kv0, q_ptr, do_ptr + (batch.to(tl.int64) * length * heads + head) * D, lse_ptr,
                delta_ptr + batch.to(tl.int64) * length * heads + head, q_row, heads, first_ptr + batch * length,
                valid_ptr + batch * length, bias_bh, dbias_bh, stride_bias_l, length, extent,
                scale * _LOG2E)  # fmt: skip
        dk, dv = _dkv_tiles(start, a, dk, dv, *args, BLOCK_M, BLOCK_N, D, PRECISION, DBIAS, True, SPLIT, ZEROS)
        dk, dv = _dkv_tiles(a, clean_end, dk, dv, *args, BLOCK_M, BLOCK_N, D, PRECISION, DBIAS, False, SPLIT, ZEROS)
        dk, dv = _dkv_tiles(b, stop, dk, dv, *args, BLOCK_M, BLOCK_N, D, PRECISION, DBIAS, True, SPLIT, ZEROS)
        if DBIAS and ZEROS:
            # The gradient of the logits is left unfilled: the queries past the last tile above (later documents, or
            # past the window) and the keys before the row get their zeros here, within the extent.
            reach_end = tl.minimum(kv0 + BLOCK_N - 1 + extent, length)
            _dbias_zero_tiles((stop + BLOCK_M - 1) // BLOCK_M * BLOCK_M, reach_end, kv0, dbias_bh, stride_bias_l,
                              length, extent, BLOCK_M, BLOCK_N, SPLIT)  # fmt: skip
            for m in range(pid_n + 1, (extent + BLOCK_N - 1) // BLOCK_N + 1, tl.num_programs(0)):
                kv0_before = -m * BLOCK_N
                _dbias_zero_tiles(0, tl.minimum(kv0_before + BLOCK_N - 1 + extent, length), kv0_before, dbias_bh,
                                  stride_bias_l, length, extent, BLOCK_M, BLOCK_N, SPLIT)  # fmt: skip
    if SPLIT == 1:
        tl.store(dk_ptr + kv_at, (dk * scale).to(dk_ptr.dtype.element_ty), mask=kv_ok[:, None])
        tl.store(dv_ptr + kv_at, dv.to(dv_ptr.dtype.element_ty), mask=kv_ok[:, None])
    else:  # fp32 partials, [dk, dv] x SPLIT x the size of dk, which _dkv_sum_kernel sums in split order
        size = tl.num_programs(1).to(tl.int64) * length * D
        tl.store(dk_ptr + tl.program_id(2) * size + kv_at, dk, mask=kv_ok[:, None])
        tl.store(dk_ptr + (SPLIT + tl.program_id(2)) * size + kv_at, dv, mask=kv_ok[:, None])


@triton.jit
def _dkv_sum_kernel(part_ptr, dk_ptr, dv_ptr, total, scale, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    """``dk = scale * sum(partial dk)`` and ``dv = sum(partial dv)`` over the ``SPLIT`` partials, summed in fp32 in
    split order, so the result is the same every run."""
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = at < total
    size = total.to(tl.int64)
    dk = tl.zeros([BLOCK], tl.float32)
    dv = tl.zeros([BLOCK], tl.float32)
    for split in tl.static_range(SPLIT):
        dk += tl.load(part_ptr + split * size + at, mask=live, other=0.0)
        dv += tl.load(part_ptr + (SPLIT + split) * size + at, mask=live, other=0.0)
    tl.store(dk_ptr + at, (dk * scale).to(dk_ptr.dtype.element_ty), mask=live)
    tl.store(dv_ptr + at, dv.to(dv_ptr.dtype.element_ty), mask=live)


@triton.jit
def _delta_kernel(out_ptr, do_ptr, delta_ptr, total, D: tl.constexpr, ROWS: tl.constexpr):
    """``delta[i] = sum(out[i] * do[i])`` over each row of ``D``, in fp32."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    at = rows[:, None] * D + tl.arange(0, D)[None, :]
    live = (rows < total)[:, None]
    prod = tl.load(out_ptr + at, mask=live, other=0.0).to(tl.float32) * tl.load(do_ptr + at, mask=live, other=0.0)
    tl.store(delta_ptr + rows, tl.sum(prod, 1), mask=rows < total)


def _precision(dtype: torch.dtype) -> str:
    return "ieee" if dtype == torch.float32 else "tf32"


def _skew(src: torch.Tensor, dst: torch.Tensor, n_src: int, n_dst: int, ring: int) -> torch.Tensor:
    batch, heads, length = src.shape[:3]
    _skew_kernel[(triton.cdiv(length, 8), batch * heads)](
        src, dst, length, heads, n_src, n_dst, ring, *src.stride()[:3], *dst.stride()[:3], ROWS=8, COLS=256
    )
    return dst


def _tiles(device: torch.device) -> dict[str, tuple[int, int, int, int]]:
    """The tile table for ``device``'s card, read at every call."""
    return (
        WIDE_TILES if device.type == "cuda" and _shared_memory(device.index) > _WIDE_SHARED_MEMORY else DEFAULT_TILES
    )


_SINGLE_STAGE_DQ_TOKENS = 8192


def _dq_tiles_for(tiles: dict[str, tuple[int, int, int, int]], tokens: int) -> dict[str, tuple[int, int, int, int]]:
    """``tiles`` with the query-gradient kernel's pipeline stages set by ``HALO_ATTN_DQ_STAGES``: unset, one stage when the
    call holds at most 8192 tokens (B300: faster by 5% at 1k tokens, slower by 3% at 32k); ``0`` never changes the stages; ``n`` > 0
    always runs ``n`` stages. The stages change no arithmetic, so the results are bit for bit the same."""
    stages = env_int("HALO_ATTN_DQ_STAGES", None)
    if stages is None:
        stages = 1 if tokens <= _SINGLE_STAGE_DQ_TOKENS else 0
    if stages <= 0:
        return tiles
    return {**tiles, "dq": (*tiles["dq"][:3], stages)}


@functools.cache
def _shared_memory(index: int | None) -> int:
    return torch.cuda.get_device_properties(index).shared_memory_per_block_optin


@functools.cache
def _multiprocessors(index: int | None) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


# Fewest query tiles, on average, a program of a split key-gradient kernel keeps: below it the per-program start-up
# and the partial sums cost more than the shorter loop saves (measured: 1k tokens lost with 8 or 2 tiles each, 4k won
# with 16 or more).
_MIN_TILES_PER_SPLIT = 16


def _dkv_split(device: torch.device, programs: int, query_tiles: int) -> int:
    """How many programs share each key tile's query range in the key-gradient kernel. ``HALO_ATTN_DKV_SPLIT`` 0 (the
    default) picks it: the smallest of 2, 4 and 8 that gives the card two programs per multiprocessor, and none that
    leaves a program under :data:`_MIN_TILES_PER_SPLIT` query tiles on average (a key tile sees half the query tiles of
    the row); 1 never splits, and 2 or more fixes it, never past a query tile each."""
    wanted = env_int("HALO_ATTN_DKV_SPLIT", 0)
    if wanted == 0:
        wanted = 1
        while (
            wanted < 8
            and device.type == "cuda"
            and programs * wanted < 2 * _multiprocessors(device.index)
            and query_tiles // 2 >= 2 * wanted * _MIN_TILES_PER_SPLIT
        ):
            wanted *= 2
    return max(1, min(wanted, query_tiles))


# Longest row whose key-gradient kernel may narrow its key tile (``HALO_ATTN_DKV_SMALL_TILE``).
_DKV_SMALL_TILE_TOKENS = 2048


def _dkv_tile(
    device: torch.device, tile: tuple[int, int, int, int], length: int, rows: int
) -> tuple[int, int, int, int]:
    """The key-gradient kernel's ``(query tile, key tile, warps, stages)`` for ``rows`` rows (batch x kv heads) of
    ``length``. ``HALO_ATTN_DKV_SMALL_TILE`` 1 (the default) halves the card's key tile, to 32 at least and at 4 warps,
    until the kernel has a program per multiprocessor, on rows up to :data:`_DKV_SMALL_TILE_TOKENS` (1k tokens of
    Inkling-2-Mini run 64 programs on a B300's 148 otherwise); 0 keeps the card's tile, and 16 or more fixes the key
    tile at any length; a kernel the card's tile splits (:func:`_dkv_split`) keeps it. The results are the same bit for
    bit: a key's gradient still sums the same query tiles in the same order, the query tiles before a narrower key tile
    adding exact zeros, and each logit's gradient is written once."""
    bm, bn, warps, stages = tile
    wanted = env_int("HALO_ATTN_DKV_SMALL_TILE", 1)
    if wanted >= 16:
        return bm, wanted, min(warps, 4) if wanted < bn else warps, stages
    if wanted != 1 or device.type != "cuda" or length > _DKV_SMALL_TILE_TOKENS:
        return tile
    narrow = bn
    while narrow > 32 and triton.cdiv(length, narrow) * rows < _multiprocessors(device.index):
        narrow //= 2
    return tile if narrow == bn else (bm, narrow, min(warps, 4), stages)


def _ring_size(extent: int) -> int:
    """A power of two over ``extent``, and over the widest key tile."""
    return max(128, 1 << (extent - 1).bit_length())


# key -> (table, the proj it was built from). The entry holds ``proj`` so its address cannot be freed and handed to a
# different tensor of the same shape and version, which would read this table.
_logits_tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _logits_table(proj: torch.Tensor, extent: int, ring: int, dtype: torch.dtype) -> torch.Tensor:
    """``[d_rel, 2 * ring]``, ``proj[:, -t % ring]`` for ``t`` in ``[0, ring)`` (0 past ``extent``) twice over. Kept per
    ``proj`` and its version (a fixed weight): rebuilding it is six small launches, which at 1k tokens cost more than
    the logits kernel."""
    key = (proj.data_ptr(), proj._version, tuple(proj.shape), dtype, proj.device, _fast_logits())
    entry = _logits_tables.get(key)
    if entry is None:
        if len(_logits_tables) >= 256:
            _logits_tables.clear()
        entry = _logits_tables[key] = (_build_logits_table(proj, extent, ring, dtype), proj.detach())
    return entry[0]


def _build_logits_table(proj: torch.Tensor, extent: int, ring: int, dtype: torch.dtype) -> torch.Tensor:
    distance = (-torch.arange(ring, device=proj.device)) % ring
    table = torch.nn.functional.pad(proj.detach().to(dtype), (0, ring - extent))[:, distance]
    table = torch.cat([table, table], dim=1).contiguous()
    return _fast_table(table, ring) if _fast_logits() else table


def _fast_logits() -> bool:
    return env_flag("HALO_FAST_ATTN_LOGITS", True)


def _fast_table(table: torch.Tensor, ring: int) -> torch.Tensor:
    """``[8, R, 2 * ring]``: the table moved ``a`` columns left (zeros past the end) for ``a`` in 0..7."""
    padded = torch.nn.functional.pad(table, (0, 8))
    return torch.stack([padded[:, a : a + 2 * ring] for a in range(8)]).contiguous()


def _logits_launch(kernel, source, table, out, tokens, length, heads, ring, *extent):
    if table.dim() == 3:
        tok = env_int("HALO_FAST_ATTN_LOGITS_TOK", 1)
        fast = _logits_fast_kernel if kernel is _logits_kernel else _logits_grad_fast_kernel
        fast[(triton.cdiv(tokens, tok),)](
            source, table, out, tokens, length, heads, ring, *extent, R=table.shape[1],
            HEADS=max(16, triton.next_power_of_2(heads)), COLS=env_int("HALO_FAST_ATTN_LOGITS_COLS", 128), TOK=tok,
            PRECISION=_precision(source.dtype), num_warps=env_int("HALO_FAST_ATTN_LOGITS_WARPS", 4),
        )  # fmt: skip
        return
    kernel[(tokens,)](
        source, table, out, length, heads, ring, *extent, R=table.shape[0],
        HEADS=max(16, triton.next_power_of_2(heads)), COLS=128, PRECISION=_precision(source.dtype), num_warps=4,
    )  # fmt: skip


def skewed_logits_fit(states: torch.Tensor, proj: torch.Tensor) -> bool:
    """Whether :func:`skewed_relative_logits` takes these: the states and a ``proj`` that takes no gradient of one dtype,
    and ``d_rel`` a power of two of at least 16."""
    d_rel = proj.shape[0]
    return (
        not proj.requires_grad
        and states.dtype == proj.dtype
        and d_rel >= 16
        and d_rel & (d_rel - 1) == 0
        and states.shape[-1] == d_rel
    )


def _skewed_logits(states: torch.Tensor, proj: torch.Tensor, table: torch.Tensor | None = None) -> torch.Tensor:
    batch, length, heads, _ = states.shape
    ring = _ring_size(proj.shape[1])
    if table is None:
        table = _logits_table(proj, proj.shape[1], ring, states.dtype)
    out = states.new_empty(batch, heads, length, ring)
    _logits_launch(_logits_kernel, states.contiguous(), table, out, batch * length, length, heads, ring)
    return out


@functools.cache
def _l2_bytes(index: int | None) -> int:
    return getattr(torch.cuda.get_device_properties(index), "L2_cache_size", 0)


def skewed_logits_pay(states: torch.Tensor, proj: torch.Tensor) -> bool:
    """Whether making the logits skewed is worth it at this size. ``HALO_ATTN_SKEWED_LOGITS`` 0 never, 1 always, 2 (the
    default) when the skewed logits of the call, ``[B, H, L, ring]``, outgrow the card's L2 cache: the old path's copies
    then go to memory, and the kernel saves them (measured on a B300: 1.03 to 1.10x from 4k tokens, 0.87 to 0.95x at 1k,
    where both copies sit in L2). An unknown L2 size keeps the old path."""
    mode = env_int("HALO_ATTN_SKEWED_LOGITS", 2)
    if mode != 2:
        return mode == 1
    if not states.is_cuda:
        return False
    batch, length, heads, _ = states.shape
    return batch * heads * length * _ring_size(proj.shape[1]) * states.element_size() > _l2_bytes(states.device.index)


class _SkewedLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, proj):
        ring = _ring_size(proj.shape[1])
        table = _logits_table(proj, proj.shape[1], ring, states.dtype)
        ctx.save_for_backward(table)
        ctx.states_shape, ctx.extent = states.shape, proj.shape[1]
        return _skewed_logits(states, proj, table)

    @staticmethod
    def backward(ctx, grad):
        (table,) = ctx.saved_tensors
        batch, length, heads, d_rel = ctx.states_shape
        grad = grad.contiguous()
        d_states = grad.new_empty(batch, length, heads, d_rel)
        _logits_launch(_logits_grad_kernel, grad, table, d_states, batch * length, length, heads, grad.shape[-1],
                       ctx.extent)  # fmt: skip
        return d_states, None


def skewed_relative_logits(states: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """``states`` ``[B, L, H, d_rel]`` times ``proj`` ``[d_rel, extent]``, the compact relative logits, made straight in
    the skewed layout :class:`RelativeAttention` reads, ``[B, H, L, ring]`` (the logits of row ``i`` by key ``j`` at column
    ``j % ring``), with its ``skewed_extent`` set. Its gradient comes back skewed, and its backward is one kernel from the
    skewed gradient to the states' gradient. The states' gradient differs from the matmul's in the order of the
    ``ring`` terms of each sum. ``proj`` takes no gradient."""
    out = _SkewedLogits.apply(states, proj)
    out.skewed_extent = proj.shape[1]
    return out


# The key of a layer's kept attention output and normalizer in its checkpoint slot.
_KEPT = "relative_attention"


class RelativeAttention(torch.autograd.Function):
    """``q`` ``[B, H, L, D]``, ``k``/``v`` ``[B, KV, L, D]`` contiguous, ``bias`` ``[B, H, L, E]`` with a contiguous last
    axis, ``sinks`` ``[B, H, L, 1]``, ``first``/``last``/``valid`` int32 ``[B, L]``. Returns the output ``[B, L, H, D]``,
    each softmax taken over its keys and its sink. A ``bias`` from :func:`skewed_relative_logits` arrives with its
    ``skewed_extent`` and is read as it is, and its gradient returns skewed.

    ``keep``, a checkpoint scope's slot dict (``HALO_KEEP_ATTN``), carries the output and normalizer from a layer's
    first forward to its recompute: the first call stores them, the recompute takes them instead of running the forward
    kernel again. The kernel is deterministic, so the backward reads the same bits either way. An output changed in
    place since (its version moved) is not taken; the kernel runs again."""

    @staticmethod
    def forward(
        ctx, q, k, v, bias, sinks, first, last, valid, scale, rebuild=None, skewed_extent=None, keep=None, window=None
    ):
        batch, heads, length, dim = q.shape
        kept = None if keep is None else keep.pop(_KEPT, None)
        if kept is not None and (kept[0]._version != kept[2] or kept[0].shape != (batch, length, heads, dim)):
            kept = None
        if skewed_extent is None:
            extent, ring = bias.shape[-1], _ring_size(bias.shape[-1])
            # A kept output with logits rebuilt in backward reads no skewed copy now.
            skewed = (
                None
                if kept is not None and rebuild is not None
                else (_skew(bias, bias.new_empty(batch, heads, length, ring), extent, ring, ring))
            )
        else:  # made skewed by :func:`skewed_relative_logits`
            if bias.shape[-1] != _ring_size(skewed_extent) or not bias.is_contiguous():
                raise ValueError(
                    f"skewed relative logits of extent {skewed_extent} are not [B, H, L, ring]: {bias.shape}"
                )
            extent, skewed = skewed_extent, bias
        sinks = sinks.reshape(batch, heads, length).contiguous()
        if kept is not None:
            out, lse = kept[0].detach(), kept[1]
        else:
            v2 = env_flag("HALO_ATTN_FWD_V2", True)
            bm, bn, warps, stages = _tiles(q.device)["fwd_v2" if v2 else "fwd"]
            out = q.new_empty(batch, length, heads, dim)
            lse = torch.empty(batch, heads, length, device=q.device, dtype=torch.float32)
            if env_flag("HALO_ATTN_V2", True) and relative_attention_v2.supported(q, skewed):
                relative_attention_v2.forward_v2(q, k, v, skewed, first, valid, sinks, out, lse, extent, scale)
            else:
                _forward_kernel[(triton.cdiv(length, bm), batch * heads)](
                    q, k, v, skewed, first, valid, sinks, out, lse,
                    length, extent, scale, heads, heads // k.shape[1], *skewed.stride()[:3],
                    BLOCK_M=bm, BLOCK_N=bn, D=dim, PRECISION=_precision(q.dtype), BRANCHLESS=v2, num_warps=warps,
                    num_stages=stages,
                )  # fmt: skip
            if keep is not None:
                keep[_KEPT] = (out, lse, out._version)
        # The skewed copy stands for the logits, ``[B, H, L, ring]``: 48 KB a token at 24 heads. ``rebuild`` is the
        # ``(states, proj)`` whose product the logits are, 0.8 KB a token, so backward skews them again.
        ctx.rebuilds = rebuild is not None
        ctx.save_for_backward(
            q, k, v, None if ctx.rebuilds else skewed, sinks, first, last, valid, out, lse, *(rebuild or ())
        )
        ctx.scale, ctx.bias_layout = scale, (bias.shape, bias.stride(), bias.dtype)
        ctx.extent, ctx.skewed, ctx.window = extent, skewed_extent is not None, window
        return out

    @staticmethod
    def backward(ctx, d_out):
        q, k, v, skewed, sinks, first, last, valid, out, lse, *rebuild = ctx.saved_tensors
        batch, heads, length, dim = q.shape
        if ctx.rebuilds:
            states, proj = rebuild
            if ctx.skewed:
                skewed = _skewed_logits(states, proj)
            else:
                dtype = ctx.bias_layout[2]
                logits = torch.matmul(states.to(dtype), proj.to(dtype)).transpose(1, 2)
                extent = logits.shape[-1]
                ring = _ring_size(extent)
                skewed = _skew(logits, logits.new_empty(batch, heads, length, ring), extent, ring, ring)
        group = heads // k.shape[1]
        d_out = d_out.contiguous()
        delta = torch.empty(batch, length, heads, device=q.device, dtype=torch.float32)
        _delta_kernel[(triton.cdiv(delta.numel(), 64),)](out, d_out, delta, delta.numel(), D=dim, ROWS=64)

        tiles = _dq_tiles_for(_tiles(q.device), batch * length)

        def config(kernel):
            bm, bn, warps, stages = tiles[kernel]
            return {"BLOCK_M": bm, "BLOCK_N": bn, "D": dim, "PRECISION": _precision(q.dtype),
                    "num_warps": warps, "num_stages": stages}  # fmt: skip

        shape, strides, dtype = ctx.bias_layout
        extent, ring, bias_strides = ctx.extent, skewed.shape[-1], skewed.stride()[:3]
        dq = dk = dv = dbias = dsinks = None
        # ``HALO_ATTN_DQ_FROM_DS``: the query gradient runs after the key gradient and reads its ``ds`` from the
        # logits' gradient that kernel wrote, the same bits where storing it in the logits' dtype rounds as the cast to
        # the keys' dtype does.
        from_ds = (
            env_flag("HALO_ATTN_DQ_FROM_DS", True)
            and ctx.needs_input_grad[0]
            and ctx.needs_input_grad[3]
            and skewed.dtype in (torch.float32, k.dtype)
        )
        skewed_grad = None
        v2_backward = (
            from_ds
            and all(ctx.needs_input_grad[:4])
            and env_flag("HALO_ATTN_V2", True)
            and env_flag("HALO_ATTN_V2_BWD", True)  # off: the v2 forward with the default backward (bisecting)
            and relative_attention_v2.supported_backward(q, k, skewed, ctx.window, ctx.extent)
        )

        def sink_gradient():  # the sink's share of each row is exp(sink - lse), and its logit carries no value
            if not ctx.needs_input_grad[4]:
                return None
            return (-torch.exp(sinks.float() - lse) * delta.transpose(1, 2)).to(sinks.dtype).unsqueeze(-1)

        def query_gradient():
            dq = torch.empty_like(q)
            _dq_kernel[(triton.cdiv(length, tiles["dq"][0]), batch * heads)](
                q, k, v, skewed, first, valid, d_out, lse, delta, dq, skewed if skewed_grad is None else skewed_grad,
                length, extent, ctx.scale, heads, group, *bias_strides, **config("dq"),
                FROM_DS=skewed_grad is not None,
            )  # fmt: skip
            return dq

        if ctx.needs_input_grad[0] and not from_ds:
            dq = query_gradient()
        if any(ctx.needs_input_grad[1:4]):
            dk, dv = torch.empty_like(k), torch.empty_like(v)
            wants_bias = ctx.needs_input_grad[3]
            zeros = wants_bias and env_flag("HALO_ATTN_NO_DKV_ZERO", True)
            if not wants_bias:
                skewed_grad = skewed
            elif zeros:  # the key-gradient kernel writes every entry within the extent, the zeros included
                skewed_grad = torch.empty_like(skewed)
            else:
                skewed_grad = torch.zeros_like(skewed)
            if v2_backward:
                relative_attention_v2.dkv_v2(q, k, v, skewed, first, last, valid, d_out, lse, delta, dk, dv, skewed_grad,
                                             extent, ctx.scale)  # fmt: skip
                if ctx.window is not None and ctx.window <= extent:  # every pair a query reaches has its ds stored
                    dq = relative_attention_v2.dq_v2(q, k, skewed_grad, first, valid, extent, ctx.scale)
                else:
                    dq = relative_attention_v2.dq_full_v2(
                        q, k, v, skewed, first, valid, d_out, lse, delta, extent, ctx.scale
                    )
                if ctx.skewed:
                    dbias = skewed_grad
                else:
                    dbias = torch.empty_strided(shape, strides, dtype=dtype, device=q.device)
                    _skew(skewed_grad, dbias, ring, extent, ring)
                return dq, dk, dv, dbias, sink_gradient(), None, None, None, None, None, None, None, None
            rows = batch * k.shape[1]
            key_tiles = triton.cdiv(length, tiles["dkv"][1])
            split = _dkv_split(q.device, key_tiles * rows, triton.cdiv(length, tiles["dkv"][0]))
            if split == 1:  # a split program's query tiles count from its key tile's start, so only unsplit narrows
                tiles = {**tiles, "dkv": _dkv_tile(q.device, tiles["dkv"], length, rows)}
                key_tiles = triton.cdiv(length, tiles["dkv"][1])
            partials = torch.empty(2, split, dk.numel(), device=q.device, dtype=torch.float32) if split > 1 else None
            _dkv_kernel[(key_tiles, batch * k.shape[1], split)](
                q, k, v, skewed, first, last, valid, d_out, lse, delta, dk if partials is None else partials,
                dv if partials is None else partials, skewed_grad,
                length, extent, ctx.scale, heads, group, *bias_strides, **config("dkv"), DBIAS=wants_bias, SPLIT=split,
                ZEROS=zeros,
            )  # fmt: skip
            if partials is not None:
                _dkv_sum_kernel[(triton.cdiv(dk.numel(), 1024),)](
                    partials, dk, dv, dk.numel(), ctx.scale, SPLIT=split, BLOCK=1024
                )
            if from_ds:
                dq = query_gradient()
            if wants_bias and ctx.skewed:
                dbias = skewed_grad
            elif wants_bias:
                dbias = torch.empty_strided(shape, strides, dtype=dtype, device=q.device)
                _skew(skewed_grad, dbias, ring, extent, ring)
        dsinks = sink_gradient()
        return dq, dk, dv, dbias, dsinks, None, None, None, None, None, None, None, None


from halo.kernels import relative_attention_v2  # noqa: E402 - it imports this module's helpers
