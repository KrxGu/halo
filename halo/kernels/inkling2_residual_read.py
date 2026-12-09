"""Inkling-2-Mini's attention-residual read as one Triton kernel pair: each row's few learned queries attend over its
block states and partial state. Forward does the norm, scores, softmax over the blocks and weighted sum in one pass at
fp32; backward recomputes them from the inputs and writes the state gradients, then a second kernel reduces the query
gradient in a fixed order. States may be any float dtype."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fused_flag import uses_fewer_kernels

_TILE = 512  # columns per step; the [blocks, queries, tile] product is held in registers
_ROW_GROUPS = 128  # programs reducing the query gradient, each over its share of the rows


@triton.jit
def _states(blocks_ptr, partial_ptr, row, b, cols, hidden, NB: tl.constexpr):
    """``[NBP, tile]`` fp32: the row's NB-1 block states, then its partial state, zero past them."""
    ok = cols[None, :] < hidden
    base = (row * (NB - 1) + b[:, None]) * hidden + cols[None, :]
    x = tl.load(blocks_ptr + base, mask=(b[:, None] < NB - 1) & ok, other=0.0).to(tl.float32)
    p = tl.load(
        partial_ptr + row * hidden + cols[None, :] + b[:, None] * 0, mask=(b[:, None] == NB - 1) & ok, other=0.0
    )
    return x + p.to(tl.float32)


@triton.jit
def _queries(ptr, first, q, cols, hidden, Q: tl.constexpr):
    """``[QP, tile]``: query ``q`` of the table at ``ptr`` (rows ``first + q``), zero past ``Q`` and ``hidden``."""
    return tl.load(
        ptr + (first + q[:, None]) * hidden + cols[None, :],
        mask=(q[:, None] < Q) & (cols[None, :] < hidden),
        other=0.0,
    )


@triton.jit
def _rows(p0, p1, p2, p3, row, q, cols, hidden, Q: tl.constexpr, SPLIT: tl.constexpr):
    """Pointers and mask of the ``[QP, tile]`` per-query rows of ``row``: one ``[rows, Q, hidden]`` buffer at ``p0``, or
    with ``SPLIT`` one ``[rows, hidden]`` buffer per query at ``p0`` to ``p3``."""
    ok = (q[:, None] < Q) & (cols[None, :] < hidden)
    if SPLIT:
        qq = q[:, None]
        base = tl.where(qq == 0, p0, tl.where(qq == 1, p1, tl.where(qq == 2, p2, p3)))
        return base + row * hidden + cols[None, :], ok
    return p0 + (row * Q + q[:, None]) * hidden + cols[None, :], ok


@triton.jit
def _scores(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    g_ptr,
    g1_ptr,
    g2_ptr,
    g3_ptr,
    row,
    hidden,
    eps,
    scale,
    NB: tl.constexpr,
    Q: tl.constexpr,
    NBP: tl.constexpr,
    QP: tl.constexpr,
    TILE: tl.constexpr,
    WITH_G: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Pass one over the row: per block ``rstd`` and the softmax ``w`` over blocks, ``[NBP, QP]``; with ``WITH_G`` also
    ``x . g`` (the raw dot of each state with each query's output gradient) and ``x . query``."""
    b, q, k = tl.arange(0, NBP), tl.arange(0, QP), tl.arange(0, TILE)
    sumsq = tl.zeros([NBP], tl.float32)
    qdot = tl.zeros([NBP, QP], tl.float32)
    gdot = tl.zeros([NBP, QP], tl.float32)
    for start in range(0, hidden, TILE):
        cols = start + k
        x = _states(blocks_ptr, partial_ptr, row, b, cols, hidden, NB)
        sumsq += tl.sum(x * x, axis=1)
        qdot += tl.sum(x[:, None, :] * _queries(query_ptr, 0, q, cols, hidden, Q)[None, :, :], axis=2)
        if WITH_G:
            g_at, g_ok = _rows(g_ptr, g1_ptr, g2_ptr, g3_ptr, row, q, cols, hidden, Q, SPLIT)
            g = tl.load(g_at, mask=g_ok, other=0.0)
            gdot += tl.sum(x[:, None, :] * g[None, :, :], axis=2)
    rstd = tl.rsqrt(sumsq / hidden + eps)
    s = tl.where(b[:, None] < NB, qdot * rstd[:, None] * scale, float("-inf"))
    e = tl.exp(s - tl.max(s, axis=0)[None, :])
    return rstd, e / tl.sum(e, axis=0)[None, :], qdot, gdot


@triton.jit
def _fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    out1_ptr,
    out2_ptr,
    out3_ptr,
    hidden,
    eps,
    scale,
    NB: tl.constexpr,
    Q: tl.constexpr,
    NBP: tl.constexpr,
    QP: tl.constexpr,
    TILE: tl.constexpr,
    SPLIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rstd, w, _, _ = _scores(
        blocks_ptr,
        partial_ptr,
        query_ptr,
        out_ptr,
        out_ptr,
        out_ptr,
        out_ptr,
        row,
        hidden,
        eps,
        scale,
        NB,
        Q,
        NBP,
        QP,
        TILE,
        False,
        False,
    )
    b, q, k = tl.arange(0, NBP), tl.arange(0, QP), tl.arange(0, TILE)
    wr = w * rstd[:, None]
    for start in range(0, hidden, TILE):
        cols = start + k
        x = _states(blocks_ptr, partial_ptr, row, b, cols, hidden, NB)
        out = tl.sum(wr[:, :, None] * x[:, None, :], axis=0)
        out_at, out_ok = _rows(out_ptr, out1_ptr, out2_ptr, out3_ptr, row, q, cols, hidden, Q, SPLIT)
        tl.store(out_at, out, mask=out_ok)


@triton.jit
def _bwd_kernel(
    g_ptr,
    g1_ptr,
    g2_ptr,
    g3_ptr,
    blocks_ptr,
    partial_ptr,
    query_ptr,
    dblocks_ptr,
    dpartial_ptr,
    coeff_ptr,
    hidden,
    eps,
    scale,
    NB: tl.constexpr,
    Q: tl.constexpr,
    NBP: tl.constexpr,
    QP: tl.constexpr,
    TILE: tl.constexpr,
    SPLIT: tl.constexpr,
    ACC: tl.constexpr,
):
    # ACC: ``dblocks`` holds another read's gradient of the same blocks, and each element becomes autograd's sum of the
    # two (both at the blocks' dtype, added in fp32, rounded once).
    # o_q = sum_b w_bq n_b, n_b = r_b x_b, score_bq = scale n_b . query_q. dw = n . g; ds = w (dw - sum_b w dw);
    # dn_b = sum_q (w_bq g_q + scale ds_bq query_q); dx_b = r_b dn_b - x_b r_b^3 mean(dn_b x_b).
    row = tl.program_id(0).to(tl.int64)
    rstd, w, qdot, gdot = _scores(
        blocks_ptr,
        partial_ptr,
        query_ptr,
        g_ptr,
        g1_ptr,
        g2_ptr,
        g3_ptr,
        row,
        hidden,
        eps,
        scale,
        NB,
        Q,
        NBP,
        QP,
        TILE,
        True,
        SPLIT,
    )
    b, q, k = tl.arange(0, NBP), tl.arange(0, QP), tl.arange(0, TILE)
    dw = rstd[:, None] * gdot
    ds = w * (dw - tl.sum(w * dw, axis=0)[None, :]) * scale
    tl.store(coeff_ptr + (row * NBP + b[:, None]) * QP + q[None, :], ds * rstd[:, None])
    cx = rstd * rstd * rstd * tl.sum(w * gdot + ds * qdot, axis=1) / hidden
    for start in range(0, hidden, TILE):
        cols = start + k
        x = _states(blocks_ptr, partial_ptr, row, b, cols, hidden, NB)
        g_at, g_ok = _rows(g_ptr, g1_ptr, g2_ptr, g3_ptr, row, q, cols, hidden, Q, SPLIT)
        g = tl.load(g_at, mask=g_ok, other=0.0)
        dn = tl.sum(
            w[:, :, None] * g[None, :, :] + ds[:, :, None] * _queries(query_ptr, 0, q, cols, hidden, Q)[None, :, :],
            axis=1,
        )
        dx = rstd[:, None] * dn - x * cx[:, None]
        ok = cols[None, :] < hidden
        at = dblocks_ptr + (row * (NB - 1) + b[:, None]) * hidden + cols[None, :]
        db = dx.to(dblocks_ptr.dtype.element_ty)
        if ACC:
            prev = tl.load(at, mask=(b[:, None] < NB - 1) & ok, other=0.0)
            db = (db.to(tl.float32) + prev.to(tl.float32)).to(dblocks_ptr.dtype.element_ty)
        tl.store(at, db, mask=(b[:, None] < NB - 1) & ok)
        tl.store(
            dpartial_ptr + row * hidden + cols[None, :] + b[:, None] * 0,
            dx.to(dpartial_ptr.dtype.element_ty),
            mask=(b[:, None] == NB - 1) & ok,
        )


@triton.jit
def _dquery_kernel(
    blocks_ptr,
    partial_ptr,
    coeff_ptr,
    out_ptr,
    rows,
    hidden,
    NB: tl.constexpr,
    NBP: tl.constexpr,
    QP: tl.constexpr,
    TILE: tl.constexpr,
    GROUPS: tl.constexpr,
):
    """``out[group] = sum over the group's rows of coeff_bq * x_b``, the query gradient's partial sums."""
    cols = tl.program_id(0) * TILE + tl.arange(0, TILE)
    group = tl.program_id(1)
    b, q = tl.arange(0, NBP), tl.arange(0, QP)
    acc = tl.zeros([QP, TILE], tl.float32)
    for row in range(group, rows, GROUPS):
        r = group.to(tl.int64) + (row - group)  # ``row`` is a plain int under the interpreter
        x = _states(blocks_ptr, partial_ptr, r, b, cols, hidden, NB)
        c = tl.load(coeff_ptr + (r * NBP + b[:, None]) * QP + q[None, :])
        acc += tl.sum(c[:, :, None] * x[:, None, :], axis=0)
    tl.store(out_ptr + (group * QP + q[:, None]) * hidden + cols[None, :], acc, mask=cols[None, :] < hidden)


def _warps(queries: int) -> int:
    """One query: a small product per row, four warps keep the loads in flight. Several: the product is four times as
    large, and two warps (more registers each) run it faster."""
    return 4 if queries == 1 else 2


class BlockGradPair:
    """Two reads of one ``blocks`` tensor whose gradients autograd would sum and nothing else adds to: the read run
    second (the giver, whose backward runs first) hands its ``dblocks`` over in place of returning it, and the first
    read's backward adds its own into that buffer in its kernel and returns the sum."""

    __slots__ = ("readers", "stash", "taken")

    def __init__(self):
        self.readers = 0
        self.stash: torch.Tensor | None = None
        self.taken = False

    @staticmethod
    def accepts(blocks: torch.Tensor) -> bool:
        """At fp32 the in-kernel add could fuse into the gradient's last multiply-add; narrower dtypes round first."""
        return blocks.dtype in (torch.bfloat16, torch.float16)


def _shape(blocks: torch.Tensor, query: torch.Tensor):
    nb, q = blocks.shape[-2] + 1, query.shape[0]
    return nb, q, triton.next_power_of_2(nb), triton.next_power_of_2(q)


def _pointers(tensors):
    """Four pointer arguments: the given tensors, the first repeated for the slots past them (masked off)."""
    return (*tensors, *tensors[:1] * (4 - len(tensors)))


def _read_forward(ctx, blocks, partial, query, eps, split: bool, pair=None):
    blocks, partial, query = blocks.contiguous(), partial.contiguous(), query.contiguous()
    ctx.eps = eps
    ctx.pair, ctx.gives = pair, False
    if pair is not None:
        pair.readers += 1
        ctx.gives = pair.readers == 2
    ctx.save_for_backward(blocks, partial, query)
    hidden = partial.shape[-1]
    nb, q, nbp, qp = _shape(blocks, query)
    if split:
        outs = [torch.empty(partial.shape, device=partial.device, dtype=torch.float32) for _ in range(q)]
    else:
        outs = [torch.empty(*partial.shape[:-1], q, hidden, device=partial.device, dtype=torch.float32)]
    _fwd_kernel[(partial.numel() // hidden,)](
        blocks,
        partial,
        query,
        *_pointers(outs),
        hidden,
        eps,
        hidden**-0.5,
        nb,
        q,
        nbp,
        qp,
        _TILE,
        split,
        num_warps=_warps(q),
    )
    return outs


def _read_backward(ctx, grads, split: bool):
    blocks, partial, query = ctx.saved_tensors
    hidden, rows = partial.shape[-1], partial.numel() // partial.shape[-1]
    nb, q, nbp, qp = _shape(blocks, query)
    # An output that took no gradient takes zeros, as unbind's backward gives it.
    grads = [torch.zeros_like(partial, dtype=torch.float32) if g is None else g.contiguous() for g in grads]
    pair = ctx.pair
    accumulate = pair is not None and not ctx.gives and pair.stash is not None
    dblocks = pair.stash if accumulate else torch.empty_like(blocks)
    if accumulate:
        pair.stash = None
    if pair is not None and not ctx.gives:
        pair.taken = True
    dpartial = torch.empty_like(partial)
    coeff = torch.empty(rows, nbp, qp, device=partial.device, dtype=torch.float32)
    _bwd_kernel[(rows,)](
        *_pointers(grads),
        blocks,
        partial,
        query,
        dblocks,
        dpartial,
        coeff,
        hidden,
        ctx.eps,
        hidden**-0.5,
        nb,
        q,
        nbp,
        qp,
        _TILE,
        split,
        accumulate,
        num_warps=_warps(q),
    )
    if ctx.gives and not pair.taken:
        pair.stash, dblocks = dblocks, None
    if uses_fewer_kernels() and not ctx.needs_input_grad[2]:
        return dblocks, dpartial, None, None, None
    parts = torch.empty(_ROW_GROUPS, qp, hidden, device=partial.device, dtype=torch.float32)
    _dquery_kernel[(triton.cdiv(hidden, _TILE), _ROW_GROUPS)](
        blocks, partial, coeff, parts, rows, hidden, nb, nbp, qp, _TILE, _ROW_GROUPS, num_warps=_warps(q)
    )
    return dblocks, dpartial, parts.sum(0)[:q], None, None


class AttentionResidualRead(torch.autograd.Function):
    """``[..., queries, hidden]`` fp32: each of ``query`` ``[queries, hidden]`` (fp32) attends over the RMS-normalized
    ``blocks`` ``[..., n, hidden]`` and ``partial`` ``[..., hidden]``, scores scaled by ``hidden ** -0.5``."""

    @staticmethod
    def forward(ctx, blocks, partial, query, eps, pair=None):
        return _read_forward(ctx, blocks, partial, query, eps, False, pair)[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _read_backward(ctx, [grad], False)


class AttentionResidualReadSplit(torch.autograd.Function):
    """:class:`AttentionResidualRead` with one ``[..., hidden]`` output per query (at most four), so a caller that takes
    them apart unbinds nothing and its backward stacks no gradient: the kernels read and write each query's rows at its
    own pointer. Same values, bit for bit."""

    @staticmethod
    def forward(ctx, blocks, partial, query, eps, pair=None):
        return tuple(_read_forward(ctx, blocks, partial, query, eps, True, pair))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        return _read_backward(ctx, list(grads), True)


def split_read_enabled() -> bool:
    """``HALO_RESID_READ_SPLIT_OUT``: the three- and four-query reads return one output per query."""
    return env_flag("HALO_RESID_READ_SPLIT_OUT", True)
