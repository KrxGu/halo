"""Inkling-2-Mini's four decoder-layer forwards with their residual sums in one pass each (``HALO_LEAN_RESIDUAL``, on
by default): the inner-layer sum reads the block residual and the attention branch at the run dtype instead of
writing fp32 copies of both, and the layer's output is rounded as it is summed. The sums stay fp32 and every output and
gradient equals upstream's bit for bit; anywhere the fused kernels do not run, the upstream expressions do."""

from __future__ import annotations

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.fused_flag import fused_flag, uses_fast_upcast
from halo.kernels.grad_slot import grad_slots, slot_for


def uses_lean_residual() -> bool:
    return env_flag("HALO_LEAN_RESIDUAL", True)


def uses_fused_layer_tail() -> bool:
    """``HALO_FUSED_LAYER_TAIL`` (off by default): the layer tail's convolutions fuse the residual sums after them."""
    return env_flag("HALO_FUSED_LAYER_TAIL", False)


def _sum(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``(a.float() + b.float()).to(dtype)``."""
    if fused_flag(a, b):
        from halo.kernels.inkling2_residual_sum import residual_sum  # noqa: PLC0415 - Triton may be missing

        return residual_sum(a, b, dtype)
    return (a.float() + b.float()).to(dtype)


def _to(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``x.to(dtype)``; under ``HALO_FAST_UPCAST`` its backward upcasts the gradient in Halo's kernel."""
    if uses_fast_upcast() and x.requires_grad and torch.is_grad_enabled() and fused_flag(x):
        from halo.kernels.upcast import cast_down  # noqa: PLC0415 - Triton may be missing

        return cast_down(x, dtype, slot_for(x))
    return x.to(dtype)


def _float(x: torch.Tensor) -> torch.Tensor:
    """``x.float()``; under ``HALO_FAST_UPCAST`` the upcast runs in Halo's kernel."""
    if uses_fast_upcast() and fused_flag(x):
        from halo.kernels.upcast import cast_up  # noqa: PLC0415 - Triton may be missing

        return cast_up(x)
    return x.float()


def _conv_sum(convolution, hidden_states, residual, dtype, conv_kwargs):
    """``_sum(residual, convolution(hidden_states, **conv_kwargs), dtype)``, the convolution and the sum in one kernel
    where both would run as kernels (``residual`` None: the convolution's output cast to ``dtype``)."""
    if uses_fused_layer_tail() and fused_flag(hidden_states, *(() if residual is None else (residual,))):
        from halo.models.families.inkling2 import fused_static_convolution  # noqa: PLC0415 - circular at load

        fused = fused_static_convolution(convolution, hidden_states, **conv_kwargs)
        if fused is not None and (residual is None or residual.shape == hidden_states.shape):
            from halo.kernels.inkling2_layer_tail import conv_residual_sum  # noqa: PLC0415 - Triton may be missing

            taps, scale, positions = fused
            return conv_residual_sum(hidden_states, taps, scale, residual, dtype, positions)
    hidden_states = convolution(hidden_states, **conv_kwargs)
    return _float(hidden_states) if residual is None else _sum(residual, hidden_states, dtype)


def _layer_tail(self, block_residual, block_states, hidden_states, dtype, mlp_message, conv_kwargs):
    """Upstream's forward from the post-attention convolution on."""
    if self.is_block_boundary:
        residual = hidden_states = _conv_sum(self.post_attention_convolution, hidden_states, None, torch.float32, conv_kwargs)
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = _conv_sum(
            self.post_attention_convolution, hidden_states, block_residual, torch.float32, conv_kwargs
        )
    hidden_states = self.mlp_input(block_states, hidden_states)[0]
    if mlp_message is not None:
        with grad_slots(hidden_states, mlp_message):
            hidden_states = self.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = self.mlp(_to(self.post_attention_layernorm(hidden_states), dtype))
    return _conv_sum(self.post_mlp_convolution, hidden_states, residual, dtype, conv_kwargs)


def _sliding_forward(
    self, hidden_states, block_states, attention_mask=None, relative_distance=None, conv_mask=None, cache=None, **kwargs
):
    dtype = hidden_states.dtype
    block_residual = hidden_states
    if self.attention_input is not None:
        hidden_states = self.attention_input(block_states, hidden_states)[0]
    hidden_states, _ = self.self_attn(
        hidden_states=_to(self.input_layernorm(hidden_states), dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        **kwargs,
    )
    conv_kwargs = {"cache": cache, "conv_mask": conv_mask, **kwargs}
    return _layer_tail(self, block_residual, block_states, hidden_states, dtype, None, conv_kwargs)


def _full_forward(
    self, hidden_states, block_states, attention_mask=None, relative_distance=None, conv_mask=None, cache=None, **kwargs
):
    dtype = hidden_states.dtype
    block_residual = hidden_states
    if self.attention_input is None:
        query_hidden_states = key_hidden_states = value_hidden_states = hidden_states
    else:
        query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=_to(self.q_input_layernorm(query_hidden_states), dtype),
        key_hidden_states=_to(self.k_input_layernorm(key_hidden_states), dtype),
        value_hidden_states=_to(self.v_input_layernorm(value_hidden_states), dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        **kwargs,
    )
    conv_kwargs = {"cache": cache, "conv_mask": conv_mask, **kwargs}
    return _layer_tail(self, block_residual, block_states, hidden_states, dtype, None, conv_kwargs)


def _taken_apart(messages):
    """The four messages: the read's ``[..., 4, hidden]`` stack unbound, or its four outputs as they come
    (``HALO_RESID_READ_SPLIT_OUT``)."""
    return messages if isinstance(messages, tuple) else messages.unbind(-2)


def _sliding_loop_forward(
    self,
    hidden_states,
    block_states,
    messages=None,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset=0,
    **kwargs,
):
    dtype = hidden_states.dtype
    block_residual = hidden_states
    hidden_states = self.attention_input(block_states, hidden_states)[0]
    mlp_message = None
    if messages is None:
        query_hidden_states = key_hidden_states = value_hidden_states = self.input_layernorm(hidden_states)
        # The one normed state's three casts are its only consumers: their gradients sum in a slot.
        with grad_slots(query_hidden_states):
            attention_inputs = [_to(query_hidden_states, dtype) for _ in range(3)]
    else:
        query_message, key_message, value_message, mlp_message = _taken_apart(messages)
        # The three gates are the only consumers of the read state and of their messages.
        with grad_slots(hidden_states, query_message, key_message, value_message):
            query_hidden_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
            key_hidden_states = self.input_layernorm(self.k_message_gate(hidden_states, key_message))
            value_hidden_states = self.input_layernorm(self.v_message_gate(hidden_states, value_message))
        attention_inputs = [_to(x, dtype) for x in (query_hidden_states, key_hidden_states, value_hidden_states)]
    hidden_states, _ = self.self_attn(
        hidden_states=attention_inputs[0],
        key_hidden_states=attention_inputs[1],
        value_hidden_states=attention_inputs[2],
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    conv_kwargs = {"cache": cache, "conv_mask": conv_mask, "cache_offset": cache_offset, **kwargs}
    return _layer_tail(self, block_residual, block_states, hidden_states, dtype, mlp_message, conv_kwargs)


def _full_loop_forward(
    self,
    hidden_states,
    block_states,
    messages=None,
    attention_mask=None,
    relative_distance=None,
    conv_mask=None,
    cache=None,
    cache_offset=0,
    **kwargs,
):
    dtype = hidden_states.dtype
    block_residual = hidden_states
    query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)
    mlp_message = None
    if messages is not None:
        query_message, key_message, value_message, mlp_message = _taken_apart(messages)
        with grad_slots(query_hidden_states, key_hidden_states, value_hidden_states, query_message, key_message,
                        value_message):  # fmt: skip
            query_hidden_states = self.q_message_gate(query_hidden_states, query_message)
            key_hidden_states = self.k_message_gate(key_hidden_states, key_message)
            value_hidden_states = self.v_message_gate(value_hidden_states, value_message)
    hidden_states, _ = self.self_attn(
        hidden_states=_to(self.q_input_layernorm(query_hidden_states), dtype),
        key_hidden_states=_to(self.k_input_layernorm(key_hidden_states), dtype),
        value_hidden_states=_to(self.v_input_layernorm(value_hidden_states), dtype),
        attention_mask=attention_mask,
        relative_distance=relative_distance,
        conv_mask=conv_mask,
        cache=cache,
        cache_offset=cache_offset,
        **kwargs,
    )
    conv_kwargs = {"cache": cache, "conv_mask": conv_mask, "cache_offset": cache_offset, **kwargs}
    return _layer_tail(self, block_residual, block_states, hidden_states, dtype, mlp_message, conv_kwargs)


LEAN_FORWARDS = {
    inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer: _sliding_forward,
    inkling2_loop_modeling.Inkling2LoopFullDecoderLayer: _full_forward,
    inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer: _sliding_loop_forward,
    inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer: _full_loop_forward,
}
