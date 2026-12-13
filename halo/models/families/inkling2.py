"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import inspect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.utils.weak import WeakIdKeyDictionary

from halo.env import env_flag
from halo.kernels.fused_flag import fused_flag, uses_lean_copies
from halo.kernels.grad_slot import slot_for
from halo.kernels.unweighted_rms_norm import unweighted_rms_norm
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_block_chunks import apply_inkling2_block_chunks, block_chunks_enabled
from halo.models.families.inkling2_lean_residual import LEAN_FORWARDS, front_norm_params, to_dtype, uses_lean_residual
from halo.models.families.inkling2_message_stacks import (
    apply_inkling2_message_stacks,
    message_stacks_installed,
    reading_in_layer,
    stacks_in_checkpoint_enabled,
)
from halo.models.gradient_checkpointing import in_backward_pass, patch_layer_forward, sizing_kept_sets
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"

# Block states -> the read pair a checkpoint recompute's first read of them opened (``HALO_RESID_READ_DBLOCK_ACCUM``).
open_block_read_pairs = WeakIdKeyDictionary()


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _weighted_block_sum(weights: torch.Tensor, stacked_states: torch.Tensor) -> torch.Tensor:
    """``weights.transpose(-1, -2) @ stacked_states`` for ``weights`` ``[..., blocks, queries]`` and ``stacked_states``
    ``[..., blocks, hidden]``, as one multiply-add per block. The blocks number one to five, so the matmul is a batch
    of one row per token with a contraction of at most five: cuBLAS hands it to MAGMA's fp32 kernel, which runs about
    25x slower than the memory-bound multiply-adds. Off (``HALO_SPLIT_READOUT`` unset), the matmul."""
    if not env_flag("HALO_SPLIT_READOUT"):
        return weights.transpose(-1, -2) @ stacked_states
    total = None
    for block in range(stacked_states.shape[-2]):
        term = weights[..., block, :, None] * stacked_states[..., block, None, :]
        total = term if total is None else total + term
    return total


def _fuses_read(block_states, partial, queries) -> bool:
    """The read kernel on states of the shape it holds in registers: at most 7 blocks and 4 queries (their padded
    product is its tile)."""
    return (
        fused_flag(partial, block_states, queries)
        and block_states.shape[-2] < 8
        and queries.shape[0] <= 4
        and block_states.shape[:-2] == partial.shape[:-1]
    )


def _block_read_pair(block_states):
    """The pair this read joins under ``HALO_RESID_READ_DBLOCK_ACCUM``, else ``None``. Only inside a checkpoint's
    recompute, where the block states are made for the one layer call and its two block reads are their only
    consumers, is autograd's sum of their gradients a sum of exactly those two."""
    from halo.kernels.inkling2_residual_read import BlockGradPair  # noqa: PLC0415 - Triton may be missing

    if not (
        env_flag("HALO_RESID_READ_DBLOCK_ACCUM", True)
        and block_states.requires_grad
        and torch.is_grad_enabled()
        and in_backward_pass()
        and BlockGradPair.accepts(block_states)
    ):
        return None
    pair = open_block_read_pairs.pop(block_states, None)
    if pair is None:
        pair = open_block_read_pairs[block_states] = BlockGradPair()
    return pair


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    queries = self.query.float().view(-1, self.query.shape[-1])
    if _fuses_read(block_states, partial_block_states, queries):
        from halo.kernels.inkling2_residual_read import (  # noqa: PLC0415 - Triton may be missing
            AttentionResidualRead,
            AttentionResidualReadSplit,
            split_read_enabled,
        )

        pair = _block_read_pair(block_states)
        if queries.shape[0] > 1 and split_read_enabled():
            # One output per query: nothing to unbind, so backward stacks no gradient.
            return AttentionResidualReadSplit.apply(block_states, partial_block_states, queries, self.norm.eps, pair)
        read = AttentionResidualRead.apply(block_states, partial_block_states, queries, self.norm.eps, pair)
        # One query: a squeeze's backward is a view, where unbind's stacks a copy of the gradient.
        if queries.shape[0] == 1 and env_flag("HALO_RESID_READ_NO_UNBIND", True):
            return (read.squeeze(-2),)
        return read.unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2)
    stacked_states = self.norm(stacked_states.float())
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return _weighted_block_sum(weights, stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _fuses_gate(hidden_states, message) -> bool:
    """The gate kernels on two states of one shape (the kernels index them alike)."""
    return fused_flag(message, hidden_states) and hidden_states.shape == message.shape


def _message_gate_forward(
    self, hidden_states: torch.Tensor, message: torch.Tensor, front=None, tail: bool = False
) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts. With ``front=(norm, dtype)`` (the layer's
    norm and run dtype; ``tail`` for the layer tail's, whose switch differs) it returns ``norm(mix).to(dtype)``, in one kernel where the front fuses."""
    if _fuses_gate(hidden_states, message):
        from halo.kernels.inkling2_message_gate import GateInput, gate_mix  # noqa: PLC0415 - Triton may be missing

        slots = slot_for(hidden_states), slot_for(message)
        gate_hidden_states = self.down_proj(
            GateInput.apply(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype, *slots)
        )
        weight_dtypes = {self.forget_gate_proj.weight.dtype, self.message_gate_proj.weight.dtype}
        # An fp32 round trip of a state that returns to its own dtype changes no value.
        if not (uses_lean_copies() and weight_dtypes == {gate_hidden_states.dtype}):
            gate_hidden_states = gate_hidden_states.float()
        forget = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
        gain = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
        params = front_norm_params(front[0], hidden_states, tail) if front is not None else None
        if params is not None:
            from halo.kernels.inkling2_layer_front import gate_norm_cast  # noqa: PLC0415 - Triton may be missing

            return gate_norm_cast(hidden_states, message, forget, gain, *params, front[1], *slots)
        mixed = gate_mix(hidden_states, message, forget, gain, *slots)
        return mixed if front is None else to_dtype(front[0](mixed), front[1])
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    mixed = (1 - forget_gate) * hidden_states + message_gate * message
    return mixed if front is None else to_dtype(front[0](mixed), front[1])


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if _fuses_read(block_states, partial_block_states, self.query[loop_layer_idx]):
        from halo.kernels.inkling2_residual_read import (  # noqa: PLC0415 - Triton may be missing
            AttentionResidualRead,
            AttentionResidualReadSplit,
            split_read_enabled,
        )

        queries = self.query[loop_layer_idx].float()
        # One output per query where the messages go straight to the lean looped forward, which takes them apart: a
        # tuple passed through a checkpoint's inputs or to upstream's forward would not do.
        if split_read_enabled() and reading_in_layer() and uses_lean_residual():
            return AttentionResidualReadSplit.apply(block_states, partial_block_states, queries, self.norm.eps)
        return AttentionResidualRead.apply(block_states, partial_block_states, queries, self.norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2)
    stacked_states = self.norm(stacked_states.float())
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return _weighted_block_sum(weights, stacked_states)


def _patch_gated_output(modeling) -> None:
    """Mini's gated output projection with ``attention * sigmoid(gate)`` as one kernel per direction."""
    gated = modeling.Inkling2LoopGatedOutputProjection

    def forward(self, attn, states):
        gate = self.gate_proj(states)
        if _fuses_gate(attn, gate):
            from halo.kernels.inkling2_message_gate import attention_gate  # noqa: PLC0415 - Triton may be missing

            return self.linear(attention_gate(attn, gate))
        return self.linear((attn.float() * torch.sigmoid(gate.float())).to(attn.dtype))

    patch_layer_forward(gated, forward)


def _log_scale_tau(log_scale: nn.Module, position_ids: torch.Tensor) -> torch.Tensor:
    """``Inkling2LoopLogScale``'s per-token factor, as it computes it."""
    floor = log_scale.log_scaling_n_floor
    return 1.0 + log_scale.log_scaling_alpha * torch.log(((position_ids + 1).float() / floor).clamp(min=1.0))


def _softcapped_swiglu_forward(upstream):
    """The EP layer latches ``experts.act_fn.forward`` at construction, after these patches, so it latches this one."""

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if fused_flag(gate, up) and gate.shape == up.shape:
            from halo.kernels.softcapped_swiglu import softcapped_swiglu  # noqa: PLC0415 - Triton may be missing

            return softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)
        return upstream(self, gate, up)

    return forward


def _softcapped_swiglu_packed_forward(self, gate_up: torch.Tensor) -> torch.Tensor:
    """``forward(*gate_up.chunk(2, dim=-1))``, its gradient one ``gate_up``-shaped tensor under the fused kernel; the EP
    layer's packed combine calls it under ``HALO_SWIGLU_PACKED_GRAD``."""
    if fused_flag(gate_up) and gate_up.shape[-1] % 2 == 0:
        from halo.kernels.softcapped_swiglu import softcapped_swiglu_packed  # noqa: PLC0415 - Triton may be missing

        return softcapped_swiglu_packed(gate_up, self.gate_softcap.softcap, self.up_softcap.softcap)
    return self.forward(*gate_up.chunk(2, dim=-1))


def _patch_fused_clip(modeling) -> None:
    """Mini's L2 clips on :func:`l2_clip` and the value norm on :func:`unweighted_rms_norm`, for a head width that is a
    power of two up to 1,024 and a scale of the heads' shape; the upstream forward otherwise."""
    fused = {
        modeling.Inkling2LoopL2Clip: lambda self, x: _l2_clip(x, self.threshold),
        modeling.Inkling2LoopScaledL2Clip: lambda self, x, position_ids=None: _l2_clip(x, self.threshold, self.scale),
        modeling.Inkling2LoopLogScaledL2Clip: lambda self, x, position_ids: _l2_clip(
            x, self.l2_clip.threshold, self.scale, _log_scale_tau(self.log_scale, position_ids)
        ),
        modeling.Inkling2LoopUnweightedRMSNorm: lambda self, x: unweighted_rms_norm(x, self.eps, x.dtype),
    }
    for cls, forward in fused.items():
        patch_layer_forward(cls, _clip_forward(forward, cls.forward))


def _l2_clip(x, threshold, scale=None, tau=None):
    from halo.kernels.l2_clip import l2_clip  # noqa: PLC0415 - Triton may be missing

    return l2_clip(x, threshold, scale, tau)


def _clip_forward(fused, upstream):
    @functools.wraps(upstream)
    def forward(self, x, *args, **kwargs):
        scale = getattr(self, "scale", None)
        ok = fused_flag(x, power_of_two=(x.shape[-1],), max_width=1024) and x.dim() >= 2
        return (fused if ok and (scale is None or scale.shape == x.shape[-2:]) else upstream)(self, x, *args, **kwargs)

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _makes_skewed_logits(states: torch.Tensor, proj: torch.Tensor) -> bool:
    """The relative logits straight in the Triton attention's skewed layout, for a plain (not sharded) fixed ``proj`` and
    states of its dtype."""
    from halo.kernels.relative_attention import (  # noqa: PLC0415 - Triton may be missing
        skewed_logits_fit,
        skewed_logits_pay,
    )

    plain = type(states.detach()) is torch.Tensor and type(proj.detach()) is torch.Tensor
    return plain and fused_flag(states, proj) and skewed_logits_fit(states, proj) and skewed_logits_pay(states, proj)


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if getattr(self, "emits_skewed_logits", False) and _makes_skewed_logits(relative_states, self.proj):
            from halo.kernels.relative_attention import skewed_relative_logits  # noqa: PLC0415 - Triton may be missing

            logits = skewed_relative_logits(relative_states, self.proj)
        else:
            # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
            logits = (relative_states @ self.proj).transpose(1, 2)
        # What the logits are the product of, for a kernel that rebuilds them in backward instead of keeping them: a
        # layer left unchecked holds its set from forward to backward, where a checkpoint recompute uses it at once.
        keeps = torch.is_grad_enabled() and (sizing_kept_sets[0] or not in_backward_pass())
        logits.relative_logits_source = (relative_states.detach(), self.proj.detach()) if keeps else None
        return logits

    return forward


def _decoder_layer_forward(upstream, lean=None):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer.
    ``lean``, upstream's forward with its residual sums fused, runs in its place under ``HALO_LEAN_RESIDUAL``."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        compact = attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        attention.relative_position_bias.emits_compact_logits = compact
        # The Triton attention takes a head width that is a power of two from 16 to 256 and whole groups of KV heads.
        head_dim = attention.head_dim
        attention.relative_position_bias.emits_skewed_logits = (
            compact
            and 16 <= head_dim <= 256
            and head_dim & (head_dim - 1) == 0
            and attention.num_heads % attention.num_key_value_heads == 0
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return (lean if lean is not None and uses_lean_residual() else upstream)(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _fuses_convolution(hidden_states, cache, conv_mask, kwargs, extra=(), group=()) -> bool:
    """The convolution kernel on a full-sequence forward of ``[batch, length, channels]`` with no padding mask or
    ``seq_idx``; ``group``, the dynamic convolution's channels per head, must be a power of two."""
    return (
        cache is None
        and conv_mask is None
        and kwargs.get("seq_idx") is None
        and fused_flag(hidden_states, *extra, power_of_two=group)
        and hidden_states.dim() == 3
    )


def _document_row(convolution, taps) -> torch.Tensor | None:
    """The one-row positions a packed row's taps stop at, None on a row holding one document."""
    return convolution.document_positions[0] if taps else None


def fused_static_convolution(convolution, hidden_states, cache=None, conv_mask=None, cache_offset=0, **kwargs):
    """``(taps, scale, positions)`` for a layer's static short convolution when the fused kernel runs it (the call
    :func:`_short_convolution_forward` would route there), else ``None``. For a caller that fuses what follows the
    convolution into the kernel: it must then do what the module's call would, here ``short_conv(hidden_states, taps,
    scale, positions=positions)``."""
    weight = convolution.conv1d.weight
    if hasattr(weight, "to_local") or not _fuses_convolution(hidden_states, cache, conv_mask, kwargs):
        return None
    taps = () if cache is not None else _layer_crossing_taps(convolution, hidden_states)
    taps_weight = weight.squeeze(1).float().flip(-1).t()
    return taps_weight, math.sqrt(convolution.conv_kernel_size + 1), _document_row(convolution, taps)


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if _fuses_convolution(hidden_states, cache, conv_mask, kwargs):
            from halo.kernels.short_conv import short_conv  # noqa: PLC0415 - Triton may be missing

            weight = self.conv1d.weight.squeeze(1).float().flip(-1).t()
            return short_conv(
                hidden_states, weight, math.sqrt(self.conv_kernel_size + 1), positions=_document_row(self, taps)
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        group, ragged = divmod(hidden_states.shape[-1], self.num_heads)
        if not ragged and _fuses_convolution(hidden_states, cache, conv_mask, kwargs, (dynamic_input,), (group,)):
            from halo.kernels.short_conv import short_conv  # noqa: PLC0415 - Triton may be missing

            weights = self.weight_proj(dynamic_input)
            scale = math.sqrt(2 * self.conv_kernel_size + 1)
            return short_conv(hidden_states, self.static_weight, scale, weights, _document_row(self, taps))
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    swiglu = cls("SoftcappedSwiGLU")
    verify_upstream_parameters(swiglu.forward, ("self", "gate", "up"), "_softcapped_swiglu_forward")
    patch_layer_forward(swiglu, _softcapped_swiglu_forward(swiglu.forward))
    swiglu.packed_forward = _softcapped_swiglu_packed_forward
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        lean = LEAN_FORWARDS.get(layer)
        if lean is not None:
            verify_upstream_parameters(layer.forward, tuple(inspect.signature(lean).parameters), lean.__name__)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward, lean))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        _patch_gated_output(inkling2_loop_modeling)
        _patch_fused_clip(inkling2_loop_modeling)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    if block_chunks_enabled():
        apply_inkling2_block_chunks()
    # Last, also when installed before these patches (the switch then set per run), so the read stays outermost.
    if stacks_in_checkpoint_enabled() or message_stacks_installed():
        apply_inkling2_message_stacks()
