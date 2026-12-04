"""The on/off switch of Halo's fused Triton kernels: on by default where CUDA is, off elsewhere, and a ``0`` or ``1`` in
the named variable overrides either way. Read at each call. Given the tensor a kernel would take, the switch is also
off where Triton cannot run it: a CPU tensor outside the Triton interpreter (``TRITON_INTERPRET=1``, which the CPU
tests set), so the upstream code runs there."""

import os

import torch

from halo.env import env_flag


def fused_flag(name: str, tensor: torch.Tensor | None = None) -> bool:
    on = env_flag(name, torch.cuda.is_available())
    return on and (tensor is None or tensor.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
