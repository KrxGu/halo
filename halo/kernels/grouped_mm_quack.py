"""QuACK's varlen-M CuTe GEMM for row-grouped bf16 expert GEMMs at few rows per group, behind
``HALO_GROUPED_MM_QUACK`` (on). ``[rows, K]`` stacked by group times ``[G, K, N]`` (either major) at ``F.grouped_mm``'s
int32 end offsets, on SM100 (B200) only. Bit-equal to torch's CUTLASS grouped GEMM at the expert shapes, at a fixed
tile per row bucket, so nothing autotunes; past ``QUACK_MAX_MEAN_ROWS`` torch's kernel is as fast."""

from __future__ import annotations

import importlib.util

import torch
from torch import nn

from halo.env import env_flag

# Most mean rows per group QuACK takes; at 512 (8k tokens x1 on Inkling-2-Mini) torch's grouped GEMM is as fast.
QUACK_MAX_MEAN_ROWS = 256
# Mean rows per group past which a wide-K N-major forward takes the 256-row, two-CTA tile. The expert warm-up's two row
# counts (1 and 129) land one on each side, so both binaries compile at load.
QUACK_SMALL_TILE_MAX_MEAN_ROWS = 128
# The narrowest K and N the tiles serve; below it (the LoRA adapters' rank) torch's kernel runs.
QUACK_MIN_DIM = 256
# QuACK 0.6.4 with CuTe DSL 4.6.2 is reported wrong on SM103 (B300), so only SM100 takes it.
QUACK_CAPABILITY = (10, 0)

_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_QUACK_INSTALLED = importlib.util.find_spec("quack") is not None

_configs: dict[tuple[int, int, int, int], object] = {}


def _config(tile_m: int, tile_n: int, cluster_m: int, cluster_n: int):
    from quack.gemm_config import GemmConfig  # noqa: PLC0415 - optional, arch-specific dependency

    key = (tile_m, tile_n, cluster_m, cluster_n)
    if key not in _configs:
        _configs[key] = GemmConfig(
            tile_m=tile_m, tile_n=tile_n, cluster_m=cluster_m, cluster_n=cluster_n, pingpong=False,
            is_dynamic_persistent=True, device_capacity=10,
        )
    return _configs[key]


def _aligned(t: torch.Tensor) -> bool:
    """One unit stride and every other stride and the base 16-byte aligned, as QuACK's TMA descriptors require."""
    strides = t.stride()[-2:]
    return 1 in strides and all(s % 8 == 0 for s in strides if s != 1) and t.data_ptr() % 16 == 0


def uses_quack_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """Whether :func:`grouped_mm_quack` takes this ``F.grouped_mm`` call."""
    return (
        offs is not None
        and mat_a.is_cuda
        and mat_a.dim() == 2
        and mat_b.dim() == 3
        and mat_a.dtype == mat_b.dtype == torch.bfloat16
        and type(mat_a) in _PLAIN_TENSOR_TYPES  # a DTensor or other subclass dispatches its own way
        and type(mat_b) in _PLAIN_TENSOR_TYPES
        and 0 < mat_a.shape[0] <= QUACK_MAX_MEAN_ROWS * mat_b.shape[0]
        and min(mat_b.shape[1], mat_b.shape[2]) >= QUACK_MIN_DIM
        and mat_b.shape[1] % 8 == 0
        and mat_b.shape[2] % 8 == 0
        and mat_a.stride(-1) == 1
        and _aligned(mat_a)
        and _aligned(mat_b)
        and _QUACK_INSTALLED
        and torch.cuda.get_device_capability(mat_a.device) == QUACK_CAPABILITY
        and env_flag("HALO_GROUPED_MM_QUACK", True)
    )


def grouped_mm_quack(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)`` on QuACK for a call :func:`uses_quack_grouped_mm` admits; rows past
    ``offs[-1]`` are left unwritten."""
    from quack.gemm_interface import gemm_tuned  # noqa: PLC0415 - optional, arch-specific dependency

    rows, groups = mat_a.shape[0], mat_b.shape[0]
    wide_forward = mat_b.stride(-1) == 1 and mat_b.shape[1] >= 2048
    if rows > QUACK_SMALL_TILE_MAX_MEAN_ROWS * groups and wide_forward:
        config = _config(256, 256, 2, 1)
    else:
        config = _config(128, 192, 1, 1)
    cu_seqlens = torch.cat([offs.new_zeros(1), offs.to(torch.int32)])
    out = torch.empty(rows, mat_b.shape[-1], device=mat_a.device, dtype=mat_a.dtype)
    gemm_tuned.fn(mat_a, mat_b, out, cu_seqlens_m=cu_seqlens, config=config)
    return out
