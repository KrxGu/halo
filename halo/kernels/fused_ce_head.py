"""The softcapped head's cross-entropy without the ``[rows, vocabulary]`` fp32 planes (``HALO_FUSED_CE_HEAD``).

``plane`` is the head matmul's bf16 output ``[rows, padded]``. Today a chunk goes through :func:`softcap_forward`
(an fp32 logits plane), aten's ``log_softmax`` (an fp32 log-probability plane, three reads of the logits) and
:func:`softcap_loss_backward` (reads both planes again). Here two kernels read the bf16 plane alone:

* :func:`_stats_kernel`, one program per row: the row's max and first argmax of the softcapped logits, the sum of
  ``exp(logit - max)`` in the order aten's ``cunn_SoftMaxForward`` adds it (one running sum per emulated thread over the
  same elements in the same order, its misaligned head and tail, then its block reduction), the log of that sum and
  the row's log-probability at its target. Nothing is written but four values per row.
* :func:`_grad_kernel`: the bf16 gradient of the loss, with ``logp`` recomputed as ``(logit - max) - log(sum)``
  exactly as aten's forward epilogue rounds it, then the same backward arithmetic as :func:`softcap_loss_backward`.

The softcap steps are :mod:`halo.kernels.head_softcap`'s, so every value is bit for bit what that path computes. The
loss total is left to the caller (aten's ``nll_loss`` over the per-row log-probabilities, same reduction order).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.head_softcap import _exp, _inverse, _minus_product, _mul, _softcap_grad, _softcap_tanh

# aten's softmax block: min(1024, columns) threads rounded as SoftMaxForward_getBlockSize does, 4 floats per vector
# load. The kernel emulates 1024 threads of 4-wide loads, which is what every vocabulary above 4096 gets.
_THREADS = 1024
_ILP = 4
_MIN_COLUMNS = 8 * _THREADS
_STATS_WARPS = 8
_GRAD_BLOCK = 1024
_MAX_BLOCK = 4096


@triton.jit
def _log(x, EXACT: tl.constexpr):
    if EXACT:
        return tl.extra.cuda.libdevice.log(x)
    else:
        return tl.log(x)


@triton.jit
def _logit(plane_ptr, row, cols, inside, plane_stride, inv_cap, cap, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    """The softcapped logit ``tanh(x / cap) * cap`` of columns ``cols`` of ``row`` (garbage where not ``inside``)."""
    t = _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK, EXACT)
    return _mul(t, tl.full([BLOCK], cap, tl.float32), EXACT)


@triton.jit
def _tree32(x, LANES: tl.constexpr):
    """Sum of 32 ``LANES``-wide groups by ``__shfl_down`` halving: lane i += lane i + 16, then + 8, 4, 2, 1; the value of
    lane 0 of every group. ``x`` is ``[G, 32]``; returns ``[G]``."""
    x = tl.sum(tl.reshape(x, [LANES, 2, 16]), axis=1)
    x = tl.sum(tl.reshape(x, [LANES, 2, 8]), axis=1)
    x = tl.sum(tl.reshape(x, [LANES, 2, 4]), axis=1)
    x = tl.sum(tl.reshape(x, [LANES, 2, 2]), axis=1)
    return tl.sum(x, axis=1)


@triton.jit
def _block_sum(acc, REDUCE: tl.constexpr):
    """Reduces the 1024 per-thread sums as aten's ``blockReduce`` does. ``REDUCE`` 0: warp shuffle tree, then the 32
    warp sums through the same tree. 1: each of the first 32 lanes adds its 32 consecutive values in order, then lane 0
    adds those 32 in order."""
    if REDUCE == 0:
        warps = _tree32(tl.reshape(acc, [32, 32]), 32)
        return tl.sum(tl.reshape(_tree32(tl.reshape(warps, [1, 32]), 1), [1]), axis=0)
    else:
        grid = tl.reshape(acc, [32, 32])
        cols = tl.arange(0, 32)
        lane = tl.zeros([32], tl.float32)
        for i in tl.static_range(32):
            lane = lane + tl.sum(tl.where(cols[None, :] == i, grid, 0.0), axis=1)
        total = 0.0
        idx = tl.arange(0, 32)
        for i in tl.static_range(32):
            total = total + tl.sum(tl.where(idx == i, lane, 0.0), axis=0)
        return total


@triton.jit
def _stats_kernel(
    plane_ptr,
    targets_ptr,
    max_ptr,
    log_sum_ptr,
    index_ptr,
    logp_target_ptr,
    columns,
    plane_stride,
    inv_cap,
    cap,
    ignore_index,
    THREADS: tl.constexpr,
    BLOCK: tl.constexpr,
    REDUCE: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    target = tl.load(targets_ptr + row)
    if target == ignore_index:
        # An ignored row adds nothing to the loss and its gradient is zero: no statistics are read.
        tl.store(max_ptr + row, 0.0)
        tl.store(log_sum_ptr + row, 0.0)
        tl.store(index_ptr + row, 0)
        tl.store(logp_target_ptr + row, 0.0)
        return
    # Pass 1: the row max and the first index of it (a NaN, the first one, wins as in torch.argmax).
    lanes = tl.arange(0, BLOCK)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    best_at = tl.full([BLOCK], 2147483647, tl.int32)
    nan_at = tl.full([BLOCK], 2147483647, tl.int32)
    for start in range(0, columns, BLOCK):
        cols = start + lanes
        inside = cols < columns
        y = _logit(plane_ptr, row, cols, inside, plane_stride, inv_cap, cap, BLOCK, EXACT)
        nan = (y != y) & inside
        nan_at = tl.minimum(nan_at, tl.where(nan, cols, 2147483647))
        y = tl.where(inside & ~nan, y, float("-inf"))
        better = y > best
        best = tl.where(better, y, best)
        best_at = tl.where(better, cols, best_at)
    first_nan = tl.min(nan_at, axis=0)
    top = tl.max(best, axis=0)
    first_top = tl.min(tl.where(best == top, best_at, 2147483647), axis=0)
    has_nan = first_nan < 2147483647
    top = tl.where(has_nan, float("nan"), top)
    # Pass 2: aten's per-thread sums. Row r of a contiguous fp32 plane starts (r * columns) % 4 floats past a 16 byte
    # boundary; its first partial vector is read one float per thread, then 4 floats per thread per step.
    shift = ((row * columns) % 4).to(tl.int32)
    tid = tl.arange(0, THREADS)
    acc = tl.zeros([THREADS], tl.float32)
    start = 0
    size = columns
    if shift > 0:
        cols = tid - shift
        ok = tid >= shift
        y = _logit(plane_ptr, row, cols, ok, plane_stride, inv_cap, cap, THREADS, EXACT)
        acc = acc + tl.where(ok, _exp(y - top, EXACT), 0.0)
        start = THREADS - shift
        size = columns + shift - THREADS
    last = size % (4 * THREADS)
    for offset in range(0, size - last, 4 * THREADS):
        for j in tl.static_range(4):
            cols = start + offset + tid * 4 + j
            y = _logit(plane_ptr, row, cols, cols < columns, plane_stride, inv_cap, cap, THREADS, EXACT)
            acc = acc + _exp(y - top, EXACT)
    for offset in range(size - last, size, THREADS):
        cols = start + offset + tid
        ok = (offset + tid) < size
        y = _logit(plane_ptr, row, cols, ok, plane_stride, inv_cap, cap, THREADS, EXACT)
        acc = acc + tl.where(ok, _exp(y - top, EXACT), 0.0)
    total = _block_sum(acc, REDUCE)
    log_sum = _log(total, EXACT)
    # The row's log-probability at its target, as the forward epilogue computes every one.
    pick = tl.arange(0, 1)
    y_target = _logit(plane_ptr, row, target + pick, pick == pick, plane_stride, inv_cap, cap, 1, EXACT)
    logp_target = tl.sum((y_target - top) - log_sum, axis=0)
    tl.store(max_ptr + row, top)
    tl.store(log_sum_ptr + row, log_sum)
    tl.store(index_ptr + row, tl.where(has_nan, first_nan, first_top))
    tl.store(logp_target_ptr + row, logp_target)


@triton.jit
def _grad_kernel(
    plane_ptr,
    targets_ptr,
    scale_ptr,
    max_ptr,
    log_sum_ptr,
    out_ptr,
    columns,
    padded,
    plane_stride,
    out_stride,
    inv_cap,
    cap,
    ignore_index,
    BLOCK: tl.constexpr,
    FMA: tl.constexpr,
    LOG_SOFTMAX_FMA: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    target = tl.load(targets_ptr + row)
    if target == ignore_index:
        # nll gradient 0 at every column: ``0 - exp(logp) * 0`` through the softcap backward is +0 (and 0 in the padding).
        tl.store(out_ptr + row * out_stride + cols, tl.zeros([BLOCK], out_ptr.dtype.element_ty), mask=cols < padded)
        return
    inside = cols < columns
    t = _softcap_tanh(plane_ptr, row, cols, inside, plane_stride, inv_cap, BLOCK, EXACT)
    y = _mul(t, tl.full([BLOCK], cap, tl.float32), EXACT)
    top = tl.load(max_ptr + row)
    log_sum = tl.load(log_sum_ptr + row)
    logp = (y - top) - log_sum
    nll = -tl.load(scale_ptr)
    total = tl.where(cols == cols, nll, 0.0)
    grad = tl.where(cols == target, nll, 0.0)
    grad = _minus_product(grad, _exp(logp, EXACT), total, LOG_SOFTMAX_FMA, EXACT)
    grad = _softcap_grad(grad, t, inside, inv_cap, cap, BLOCK, FMA, EXACT)
    tl.store(out_ptr + row * out_stride + cols, grad.to(out_ptr.dtype.element_ty), mask=cols < padded)


def row_statistics(
    plane: torch.Tensor, targets: torch.Tensor, columns: int, cap: float, ignore_index: int, *, reduce: int = 0
):
    """``(max, log_sum, argmax, logp_target)`` per row of the softcapped logits of ``plane`` ``[rows, padded]``: the row
    max, ``log(sum(exp(logit - max)))`` as aten's ``log_softmax`` forward has it, the first index of the max, and
    ``log_softmax(logits)[target]`` (all 0 for a row whose target is ``ignore_index``)."""
    rows = plane.shape[0]
    top = torch.empty(rows, dtype=torch.float32, device=plane.device)
    log_sum = torch.empty_like(top)
    index = torch.empty(rows, dtype=torch.int32, device=plane.device)
    logp_target = torch.empty_like(top)
    if rows:
        _stats_kernel[(rows,)](
            plane,
            targets,
            top,
            log_sum,
            index,
            logp_target,
            columns,
            plane.stride(0),
            _inverse(cap),
            float(cap),
            ignore_index,
            THREADS=_THREADS,
            BLOCK=_MAX_BLOCK,
            REDUCE=reduce,
            EXACT=plane.is_cuda,
            num_warps=_STATS_WARPS,
        )
    return top, log_sum, index.long(), logp_target


def loss_gradient(
    plane: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    top: torch.Tensor,
    log_sum: torch.Tensor,
    columns: int,
    cap: float,
    ignore_index: int,
    out: torch.Tensor,
    *,
    fma: bool = True,
    log_softmax_fma: bool = True,
) -> None:
    """Writes into ``out`` ``[rows, padded]`` the bf16 gradient of ``plane[:, :columns]`` for the summed softcap
    cross-entropy whose gradient is ``scale`` (0-d fp32), from :func:`row_statistics`' ``top`` and ``log_sum``."""
    rows = plane.shape[0]
    if rows:
        grid = (rows, triton.cdiv(out.shape[1], _GRAD_BLOCK))
        _grad_kernel[grid](
            plane,
            targets,
            scale,
            top,
            log_sum,
            out,
            columns,
            out.shape[1],
            plane.stride(0),
            out.stride(0),
            _inverse(cap),
            float(cap),
            ignore_index,
            BLOCK=_GRAD_BLOCK,
            FMA=fma,
            LOG_SOFTMAX_FMA=log_softmax_fma,
            EXACT=plane.is_cuda,
        )
