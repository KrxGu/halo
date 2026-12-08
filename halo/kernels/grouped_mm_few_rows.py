"""Triton grouped GEMM for few rows per group (MoE experts at batch 1), behind ``HALO_GROUPED_MM_FEW_ROWS=1``:
``[rows, K]`` stacked by group times ``[G, K, N]`` (any strides) at ``F.grouped_mm``'s int32 end offsets, rows past
``offs[-1]`` unwritten. A persistent grid walks the (group, row tile, column tile) list on device, with no host sync.
Each output keeps one fp32 accumulator over K and rounds once: torch's CUTLASS kernel's precision, but not bit-equal to
it, as the MMA shape and K chunking inside a tile differ."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

# Mean rows per group at or below which the dispatch takes this kernel: 64, 128, 256, 512 at 1k, 2k, 4k, 8k tokens x1
# on Inkling-2-Mini (top-8 over 128 experts). Past it torch's large CUTLASS tile is already near peak.
FEW_ROWS_MAX_MEAN_ROWS = 512
# Mean rows per group at or below which the small config runs; the expert warmup's two row counts (1 and 129) land
# one on each side, so both binaries compile before any graph capture.
SMALL_CONFIG_MAX_MEAN_ROWS = 128


class TileConfig(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    num_stages: int
    num_warps: int
    programs_per_sm: int = 1


SMALL_CONFIG = TileConfig(64, 128, 128, 3, 4, 2)
MEDIUM_CONFIG = TileConfig(128, 128, 64, 4, 8, 1)


def pick_config(total_rows: int, num_groups: int) -> TileConfig:
    return SMALL_CONFIG if total_rows <= SMALL_CONFIG_MAX_MEAN_ROWS * num_groups else MEDIUM_CONFIG


@triton.jit(do_not_specialize=["num_programs"])
def _grouped_mm_few_rows_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    offs_ptr,
    num_groups,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    num_programs,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    tile = tl.program_id(0)
    n_tiles = tl.cdiv(N, BLOCK_N)
    k_steps = tl.cdiv(K, BLOCK_K)
    tiles_before = 0
    start = 0
    b_group = b_ptr
    for g in range(num_groups):
        end = tl.load(offs_ptr + g)
        group_tiles = tl.cdiv(end - start, BLOCK_M) * n_tiles
        # Column tiles fastest: concurrent programs share the group's activation rows.
        while (tile >= tiles_before) & (tile < tiles_before + group_tiles):
            local = tile - tiles_before
            rm = start + (local // n_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
            rn = (local % n_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
            rk = tl.arange(0, BLOCK_K)
            row_ok = rm < end
            col_ok = rn < N
            a_ptrs = a_ptr + rm.to(tl.int64)[:, None] * stride_am + rk[None, :] * stride_ak
            b_ptrs = b_group + rk[:, None] * stride_bk + rn[None, :] * stride_bn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kk in tl.range(0, k_steps, num_stages=NUM_STAGES):
                k_ok = rk < K - kk * BLOCK_K
                a = tl.load(a_ptrs, mask=row_ok[:, None] & k_ok[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_ok[:, None] & col_ok[None, :], other=0.0)
                acc = tl.dot(a, b, acc, out_dtype=tl.float32)
                a_ptrs = a_ptrs + BLOCK_K * stride_ak
                b_ptrs = b_ptrs + BLOCK_K * stride_bk
            c_ptrs = c_ptr + rm.to(tl.int64)[:, None] * stride_cm + rn[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])
            tile = tile + num_programs
        tiles_before = tiles_before + group_tiles
        start = end
        b_group = b_group + stride_bg


def _num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 4
    return torch.cuda.get_device_properties(device).multi_processor_count


def grouped_mm_few_rows(
    mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor, config: TileConfig | None = None
) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)`` for 2D ``mat_a`` and 3D ``mat_b``; ``offs`` int32 on the device."""
    total_rows, k = mat_a.shape
    groups, k_b, n = mat_b.shape
    if k != k_b or offs.shape != (groups,):
        raise ValueError(
            f"grouped_mm_few_rows takes [rows, K] x [G, K, N] with [G] offsets, got {tuple(mat_a.shape)} x "
            f"{tuple(mat_b.shape)} with {tuple(offs.shape)}"
        )
    out = torch.empty((total_rows, n), dtype=mat_a.dtype, device=mat_a.device)
    if total_rows == 0 or n == 0 or groups == 0:
        return out
    if k == 0:
        return out.zero_()
    cfg = config or pick_config(total_rows, groups)
    # Upper bound on tiles: each group adds at most one partial row tile. More programs than that would idle.
    max_tiles = (triton.cdiv(total_rows, cfg.block_m) + groups) * triton.cdiv(n, cfg.block_n)
    num_programs = max(1, min(max_tiles, _num_sms(mat_a.device) * cfg.programs_per_sm))
    _grouped_mm_few_rows_kernel[(num_programs,)](
        mat_a,
        mat_b,
        out,
        offs,
        groups,
        n,
        k,
        *mat_a.stride(),
        *mat_b.stride(),
        *out.stride(),
        num_programs,
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n,
        BLOCK_K=cfg.block_k,
        NUM_STAGES=cfg.num_stages,
        num_warps=cfg.num_warps,
    )
    return out
