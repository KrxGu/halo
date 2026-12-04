"""Inkling-2-Mini's fp32 glue as ``torch.compile``d functions, behind ``HALO_INKLING2_COMPILE_GLUE``: the
attention-residual read, the message gate and the output gate. Tensors only; a number the function needs is a closure
constant of its own compile, never an argument. One dynamic-shape compile serves every sequence length; off CUDA it
runs on ``aot_eager``."""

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
    if not cuda:
        return torch.compile(fn, dynamic=True, backend="aot_eager")
    # Inductor's coalescing analysis asserts on these graphs with a symbolic length (get_pw_red_splits, torch 2.11).
    return torch.compile(fn, dynamic=True, options={"triton.coalesce_tiling_analysis": False})


def _normalized(states: torch.Tensor) -> torch.Tensor:
    states = states.float()
    return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + EPS)


@functools.cache
def _read_fn(hidden: int, cuda: bool):
    def read(blocks, partial, query):
        stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2)
        rows = _normalized(stacked.reshape(-1, stacked.shape[-2], hidden))
        weights = ((rows.unsqueeze(-2) * query).sum(-1) * hidden**-0.5).softmax(dim=-2)
        out = (weights.unsqueeze(-1) * rows.unsqueeze(-2)).sum(-3)
        return out.reshape(*partial.shape[:-1], query.shape[0], hidden)

    return _compile(read, cuda)


def read(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """``[..., queries, hidden]``: each of ``query`` ``[queries, hidden]`` attends over the normalized blocks and the
    partial state, in fp32. Rows are flattened to three dimensions: the 5-D form trips an inductor assert on CUDA."""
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
