"""Inkling-2-Mini's fp32 glue between the matmuls as ``torch.compile``d functions, behind ``HALO_INKLING2_COMPILE_GLUE``:
the attention-residual read (stack, cast, norm, dot, softmax, weighted sum), the message gate's norms and mix, the
gated output projection's gate, and the L2 clips. Each takes tensors only; a number the function needs (a hidden width,
a clip threshold) is a closure constant of its own compile, never an argument, so a symbolic float cannot serve one
value's graph to another. One dynamic-shape compile per function serves every sequence length. Off CUDA the compile
runs the same graph on ``aot_eager``, which is what the CPU tests check against eager."""

from __future__ import annotations

import functools

import torch
import torch._dynamo

from halo.env import env_flag

# Block count, grad mode and dtype each key a guard, so one function holds a few graphs.
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
EPS = 1e-6


def enabled() -> bool:
    return env_flag("HALO_INKLING2_COMPILE_GLUE")


def _compile(fn, cuda: bool):
    return torch.compile(fn, dynamic=True, backend="inductor" if cuda else "aot_eager")


def _normalized(states: torch.Tensor) -> torch.Tensor:
    states = states.float()
    return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + EPS)


@functools.cache
def _read_fn(hidden: int, cuda: bool):
    def read(blocks, partial, query):
        stacked = _normalized(torch.cat([blocks, partial.unsqueeze(-2)], dim=-2))
        weights = ((stacked.unsqueeze(-2) * query).sum(-1) * hidden**-0.5).softmax(dim=-2)
        return (weights.unsqueeze(-1) * stacked.unsqueeze(-2)).sum(-3)

    return _compile(read, cuda)


def read(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """``[..., queries, hidden]``: each of ``query`` ``[queries, hidden]`` attends over the normalized blocks and the
    partial state, in fp32, as upstream's two matmuls and softmax."""
    return _read_fn(query.shape[-1], blocks.is_cuda)(blocks, partial, query)


@functools.cache
def _gate_input_fn(dtype: torch.dtype, cuda: bool):
    def gate_input(hidden, message):
        return torch.cat([_normalized(hidden), _normalized(message)], dim=-1).to(dtype)

    return _compile(gate_input, cuda)


def gate_input(hidden: torch.Tensor, message: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The message gate's ``down_proj`` input: both states normalized in fp32, joined, at ``dtype``."""
    return _gate_input_fn(dtype, hidden.is_cuda)(hidden, message)


@functools.cache
def _gate_mix_fn(cuda: bool):
    def gate_mix(hidden, message, forget, gain):
        return (1 - torch.tanh(forget.float())) * hidden.float() + torch.tanh(gain.float()) * message.float()

    return _compile(gate_mix, cuda)


def gate_mix(hidden, message, forget, gain) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden + tanh(gain) * message`` in fp32."""
    return _gate_mix_fn(hidden.is_cuda)(hidden, message, forget, gain)


@functools.cache
def _attention_gate_fn(cuda: bool):
    def attention_gate(attention, gate):
        return (attention.float() * torch.sigmoid(gate.float())).to(attention.dtype)

    return _compile(attention_gate, cuda)


def attention_gate(attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The gated output projection's ``attention * sigmoid(gate)``, multiplied in fp32."""
    return _attention_gate_fn(attention.is_cuda)(attention, gate)


@functools.cache
def _l2_clip_fn(threshold: float, scaled: bool, cuda: bool):
    def clip(states, scale=None):
        dtype = states.dtype
        states = states.float() * scale.float() if scaled else states.float()
        norm = torch.linalg.vector_norm(states, dim=-1, keepdim=True)
        return (states * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(dtype)

    return _compile(clip, cuda)


def l2_clip(states: torch.Tensor, threshold: float, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Upstream's L2 clip, after the learned ``scale`` when given: each head vector scaled down to ``threshold``."""
    return _l2_clip_fn(threshold, scale is not None, states.is_cuda)(*(states,) if scale is None else (states, scale))
