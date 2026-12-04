"""The on/off switch of Halo's fused Triton kernels: on by default where CUDA is, off elsewhere, and a ``0`` or ``1`` in
the named variable overrides either way. Read at each call."""

import torch

from halo.env import env_flag


def fused_flag(name: str) -> bool:
    return env_flag(name, torch.cuda.is_available())
