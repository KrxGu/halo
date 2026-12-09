"""Fused MoE glue between the router output and the expert grouped GEMMs (``HALO_FUSED_MOE_GLUE``, default off).

``sort_permute`` is the expert sort and the token permute as one autograd node. The unfused path sorts (histogram,
scan, place), then ``index_select`` re-reads ``sorted_token_idx`` and gathers every source row once per destination: each
token row is read ``top_k`` times, at roughly the whole permuted tensor again. Here the place step has already put every
slot's destination in ``dest`` (slot order), so one copy kernel reads each token row once and writes it to its ``top_k``
sorted rows: reads drop to ``1/top_k`` and the int64 index pass disappears. A pure copy, so bit-equal to the gather.
Backward is the unfused pair's own: the atomic-free ``inv_map`` gather-reduce for the tokens and the ``dest`` read-back for
the gate weights.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.moe_permute import gather_reduce_rows
from halo.kernels.moe_route_sort import launch_counting_sort

# Rows of one copy tile, columns per program.
_COPY_ROWS = 4
_COPY_BLOCK_H = 1024
# Below this many tokens the gathered rows still sit in L2 and ``index_select`` wins (RTX: 4096 tokens 0.135 vs 0.156 ms).
_COPY_MIN_ROWS = 8192


def fused_moe_glue_enabled() -> bool:
    return env_flag("HALO_FUSED_MOE_GLUE", False)


# ``n_rows`` and ``n_valid`` change with every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows", "n_valid", "stride_tokens"])
def _permute_rows_kernel(
    tokens_ptr,
    dest_ptr,
    out_ptr,
    n_rows,
    n_valid,
    hidden,
    stride_tokens,
    TOP_K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # out[dest[r * TOP_K + k]] = tokens[r] for every local slot; a non-local slot (dest == n_valid) copies nowhere.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    row_ok = rows < n_rows
    col_ok = cols < hidden
    x = tl.load(
        tokens_ptr + rows[:, None] * stride_tokens + cols[None, :], mask=row_ok[:, None] & col_ok[None, :], other=0.0
    )
    for k in tl.static_range(TOP_K):
        dest = tl.load(dest_ptr + rows * TOP_K + k, mask=row_ok, other=n_valid).to(tl.int64)
        keep = row_ok & (dest < n_valid)
        tl.store(out_ptr + dest[:, None] * hidden + cols[None, :], x, mask=keep[:, None] & col_ok[None, :])


def permute_rows(tokens: torch.Tensor, dest: torch.Tensor, n_valid: int, top_k: int) -> torch.Tensor:
    """``tokens`` copied to the ``n_valid`` sorted rows ``dest`` names (slot order, ``n_valid`` = none)."""
    n_rows, hidden = tokens.shape
    out = torch.empty((n_valid, hidden), device=tokens.device, dtype=tokens.dtype)
    if n_valid and n_rows:
        grid = (triton.cdiv(n_rows, _COPY_ROWS), triton.cdiv(hidden, _COPY_BLOCK_H))
        _permute_rows_kernel[grid](
            tokens,
            dest,
            out,
            n_rows,
            n_valid,
            hidden,
            tokens.stride(0),
            TOP_K=top_k,
            ROWS=_COPY_ROWS,
            BLOCK_H=_COPY_BLOCK_H,
        )
    return out


class _SortPermute(torch.autograd.Function):
    """``(sorted_tokens, sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map)``: the counting sort of
    ``moe_route_sort._CountingSort`` and ``MoEGatherPermute`` in one node. Tokens and gate weights take gradients."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
    ):
        if tokens.stride(-1) != 1:
            tokens = tokens.contiguous()
        dest, sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, n_valid = launch_counting_sort(
            experts, weights, num_local_experts, counts
        )
        if tokens.shape[0] < _COPY_MIN_ROWS:
            sorted_tokens = tokens.index_select(0, sorted_token_idx)
        else:
            sorted_tokens = permute_rows(tokens, dest, n_valid, experts.shape[1])
        ctx.save_for_backward(dest if ctx.needs_input_grad[1] else None, inv_map if ctx.needs_input_grad[0] else None)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        # The integer outputs take no gradient; materialized, each would cost a zero-fill in every backward.
        ctx.set_materialize_grads(False)
        return sorted_tokens, sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, grad_sorted, _token_grad, grad_sorted_weights, _expert_grad, _offs_grad, _inv_map_grad):
        dest, inv_map = ctx.saved_tensors
        grad_tokens = grad_weights = None
        if inv_map is not None and grad_sorted is not None:
            grad_tokens = gather_reduce_rows(grad_sorted, inv_map)
        if dest is not None and grad_sorted_weights is not None:
            # The zero padded on at n_valid is every non-local slot's gradient (``_CountingSort.backward``).
            grad_weights = torch.nn.functional.pad(grad_sorted_weights, (0, 1)).gather(0, dest).view(ctx.weights_shape)
        return grad_tokens, grad_weights, None, None, None


# Eager under torch.compile, as ``moe_route_sort._counting_sort``: the host counts would become graph inputs.
@torch.compiler.disable
def sort_permute(
    tokens: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
):
    """:func:`~halo.kernels.moe_route_sort.sort_routing_by_expert` and :class:`MoEGatherPermute` in one node, on CUDA.
    ``(sorted_tokens, sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map)``."""
    return _SortPermute.apply(tokens, weights, experts, num_local_experts, counts)


def warm_sort_permute_kernels(top_k: int, num_local_experts: int, hidden: int, device: torch.device, dtype) -> None:
    """One synthetic receive forward and backward, grad enabled: the copy kernel binary follows ``top_k``, ``hidden``
    and the dtype only (row counts are unspecialized)."""
    tokens = torch.zeros((1, hidden), device=device, dtype=dtype, requires_grad=True)
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_tokens, _, sorted_weights, _, _, _ = sort_permute(tokens, experts, weights, num_local_experts, counts)
    torch.autograd.grad(sorted_tokens.sum() + sorted_weights.sum(), (tokens, weights))
