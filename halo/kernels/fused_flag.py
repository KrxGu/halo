"""The on/off switch of Halo's fused Inkling 2 Triton kernels, ``HALO_INKLING2_FUSED``: on by default where CUDA is, off
elsewhere, and a ``0`` or ``1`` overrides either way. Read at each call. Given the tensors a kernel would take, it is also
off where Triton cannot run them, so the upstream code runs there: no Triton installed, a CPU tensor outside the Triton
interpreter (``TRITON_INTERPRET=1``, which the CPU tests set), a dtype the kernels do not take, tensors on two devices,
or a width the kernel's block cannot hold (``power_of_two`` widths must be one, and no wider than ``max_width``).

``HALO_INKLING2_LEAN_COPIES`` (on by default, ``0`` turns it off) is the switch of the kernels' strided reads and the
producer layouts that spare the copies in front of them; :func:`uses_lean_copies` reads it.
``HALO_INKLING2_LEAN_VALUE_NORM`` (on by default, ``0`` off) is the same for the value norm alone, read by
:func:`uses_lean_value_norm`. Either way the outputs and gradients are bit-equal; on, they skip a copy."""

import importlib.util
import os

import torch

from halo.env import env_flag

_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fused_flag(*tensors: torch.Tensor, power_of_two: tuple[int, ...] = (), max_width: int = 1 << 14) -> bool:
    if not env_flag("HALO_INKLING2_FUSED", torch.cuda.is_available()):
        return False
    if not tensors:
        return True
    first = tensors[0]
    return (
        importlib.util.find_spec("triton") is not None
        and (first.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")
        and all(t.dtype in _DTYPES and t.device == first.device for t in tensors)
        and all(0 < n <= max_width and n & (n - 1) == 0 for n in power_of_two)
    )


def uses_lean_copies() -> bool:
    return env_flag("HALO_INKLING2_LEAN_COPIES", True)


def uses_lean_value_norm() -> bool:
    return env_flag("HALO_INKLING2_LEAN_VALUE_NORM", True)


def uses_fewer_kernels() -> bool:
    return env_flag("HALO_FEWER_KERNELS", True)


def uses_fast_upcast() -> bool:
    return env_flag("HALO_FAST_UPCAST", False)
