"""QuACK's varlen-M CuTe GEMM for row-grouped bf16 expert GEMMs at few rows per group, behind
``HALO_GROUPED_MM_QUACK`` (on). ``[rows, K]`` stacked by group times ``[G, K, N]`` (either major) at ``F.grouped_mm``'s
int32 end offsets, on SM100 (B200) and SM103 (B300; ``HALO_GROUPED_MM_QUACK_SM103``, on). Bit-equal to torch's CUTLASS grouped GEMM at the expert shapes, at one fixed
tile, so nothing autotunes; past ``QUACK_MAX_MEAN_ROWS`` torch's kernel is as fast."""

from __future__ import annotations

import importlib.util

import torch
from torch import nn

from halo.env import env_flag

# Most mean rows per group QuACK takes (2k tokens x1 on Inkling-2-Mini). At 256 (4k x1) the whole step ties torch's
# grouped GEMM on a B200, so torch keeps it: QuACK runs only where it is never slower. One tile serves every call, and
# the expert warm-up's one-row count compiles it at load.
QUACK_MAX_MEAN_ROWS = 128
# The narrowest K and N the tile serves; below it (the LoRA adapters' rank) torch's kernel runs.
QUACK_MIN_DIM = 256
# SM100 (B200) and SM103 (B300). QuACK 0.6.4 with CuTe DSL 4.6.2 is reported wrong on SM103 on its varlen-K and
# row-reduce paths, which this varlen-M GEMM does not take; ``HALO_GROUPED_MM_QUACK_SM103=0`` keeps torch's kernel there.
QUACK_CAPABILITIES = ((10, 0), (10, 3))
SM103 = (10, 3)

_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_QUACK_INSTALLED = importlib.util.find_spec("quack") is not None

_configs: dict[tuple[int, int, int, int], object] = {}


def _config(tile_m: int, tile_n: int, cluster_m: int, cluster_n: int):
    from quack.gemm_config import GemmConfig  # noqa: PLC0415 - optional, arch-specific dependency

    key = (tile_m, tile_n, cluster_m, cluster_n)
    if key not in _configs:
        _configs[key] = GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            pingpong=False,
            is_dynamic_persistent=True,
            device_capacity=10,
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
        and env_flag("HALO_GROUPED_MM_QUACK", True)
        and _capability_admitted(torch.cuda.get_device_capability(mat_a.device))
    )


def _capability_admitted(capability: tuple[int, int]) -> bool:
    return capability in QUACK_CAPABILITIES and (capability != SM103 or env_flag("HALO_GROUPED_MM_QUACK_SM103", True))


def grouped_mm_quack(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)`` on QuACK for a call :func:`uses_quack_grouped_mm` admits; rows past
    ``offs[-1]`` are left unwritten."""
    from quack.gemm_interface import gemm_tuned  # noqa: PLC0415 - optional, arch-specific dependency

    cu_seqlens = torch.cat([offs.new_zeros(1), offs.to(torch.int32)])
    out = torch.empty(mat_a.shape[0], mat_b.shape[-1], device=mat_a.device, dtype=mat_a.dtype)
    gemm_tuned.fn(mat_a, mat_b, out, cu_seqlens_m=cu_seqlens, config=_config(128, 192, 1, 1))
    return out
