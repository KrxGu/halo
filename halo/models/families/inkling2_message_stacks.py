"""Inkling-2-Mini's later loop passes run their message read inside each looped layer's checkpoint
(``HALO_INKLING2_STACKS_IN_CKPT``): the layer takes what the read reads (previous pass's block and hidden states, kept
anyway) instead of the fp32 ``[tokens, 4, hidden]`` stack a checkpoint would hold to backward. Same function on the same
inputs, so messages and gradients are the plain path's; one more read per checkpointed looped call in backward."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward

logger = logging.getLogger(__name__)

SWITCH = "HALO_INKLING2_STACKS_IN_CKPT"
_LOOP_LAYER_CLASS_NAMES = ("Inkling2LoopFullLoopDecoderLayer", "Inkling2LoopSlidingLoopDecoderLayer")
# Keyword the layer call carries to its forward: the read's ``loop_layer_idx`` (an int, so a layer graph's signature
# stays keyable); the two tensors it reads are the call's last two positional arguments.
_INDEX_KWARG = "_message_layer_idx"
# On the layer instance, outside its module tree (no parameter or state-dict entry): the read to run.
_SOURCE_ATTR = "_message_source"
_PATCHED_ATTR = "_messages_in_checkpoint_patched"
# On each looped layer class: the reading forward this module last installed there.
_FORWARD_ATTR = "_message_reading_forward"
# Text-model forwards running with the switch on: only their message reads defer.
_deferring = [0]
_warned_trainable = []
# Reads running inside a looped layer's forward, whose messages go straight to that forward.
_reading_in_layer = [0]


def stacks_in_checkpoint_enabled() -> bool:
    return env_flag(SWITCH, True)


class DeferredMessages:
    """A message read not yet run: what upstream's text model passes to the looped layer in place of its messages."""

    __slots__ = ("block_states", "loop_layer_idx", "partial_block_states", "source")

    def __init__(self, source: nn.Module, block_states, partial_block_states, loop_layer_idx: int):
        self.source = source
        self.block_states = block_states
        self.partial_block_states = partial_block_states
        self.loop_layer_idx = loop_layer_idx

    def resolve(self) -> torch.Tensor:
        return _read(self.source, self.block_states, self.partial_block_states, self.loop_layer_idx)


def _read(source: nn.Module, block_states, partial_block_states, loop_layer_idx: int) -> torch.Tensor:
    # ``nn.Module.__call__``, past the deferring ``__call__`` below, with the module's hooks.
    return nn.Module.__call__(source, block_states, partial_block_states, loop_layer_idx)


def _defers(source: nn.Module, block_states, partial_block_states, loop_layer_idx) -> bool:
    if not (_deferring[0] and torch.is_grad_enabled() and source.training and isinstance(loop_layer_idx, int)):
        return False
    if not (isinstance(block_states, torch.Tensor) and isinstance(partial_block_states, torch.Tensor)):
        return False
    # A trainable query would get no gradient through a layer's CUDA graph, which holds the layer's parameters alone.
    if any(param.requires_grad for param in source.parameters()):
        if not _warned_trainable:
            _warned_trainable.append(True)
            logger.warning(f"{SWITCH}: message_input trains, so its reads stay outside the layer checkpoints.")
        return False
    return True


def _deferring_message_call(call):
    @functools.wraps(call)
    def message_call(self, *args, **kwargs):
        if len(args) == 3 and not kwargs and _defers(self, *args):
            return DeferredMessages(self, *args)
        return call(self, *args, **kwargs)

    return message_call


def _taking_read_inputs(call):
    """The looped layer's ``__call__``: deferred messages become the read's two tensors, last among the positional
    arguments (a reentrant checkpoint tracks positional tensors alone), and the read's index a keyword."""

    @functools.wraps(call)
    def layer_call(self, *args, **kwargs):
        deferred = [index for index, arg in enumerate(args) if isinstance(arg, DeferredMessages)]
        keyword = isinstance(kwargs.get("messages"), DeferredMessages)
        if not deferred and not keyword:
            return call(self, *args, **kwargs)
        if keyword:
            messages = kwargs.pop("messages")
        else:
            messages = args[deferred[0]]
            args = args[: deferred[0]] + args[deferred[0] + 1 :]
        self.__dict__[_SOURCE_ATTR] = messages.source
        return call(
            self,
            *args,
            messages.block_states,
            messages.partial_block_states,
            **{**kwargs, _INDEX_KWARG: messages.loop_layer_idx},
        )

    return layer_call


def _reading_forward(upstream):
    """Inside the checkpoint: the read, then the layer with its messages where upstream takes them (third)."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        loop_layer_idx = kwargs.pop(_INDEX_KWARG, None)
        if loop_layer_idx is None:
            return upstream(self, *args, **kwargs)
        *args, block_states, partial_block_states = args
        _reading_in_layer[0] += 1
        try:
            messages = _read(self.__dict__[_SOURCE_ATTR], block_states, partial_block_states, loop_layer_idx)
        finally:
            _reading_in_layer[0] -= 1
        return upstream(self, *args, messages, **kwargs)

    return forward


def _scoped_text_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        on = stacks_in_checkpoint_enabled()
        _deferring[0] += on
        try:
            return upstream(self, *args, **kwargs)
        finally:
            _deferring[0] -= on

    return forward


def reading_in_layer() -> bool:
    """A message read whose result goes straight to the looped layer's forward, past any checkpoint's inputs."""
    return _reading_in_layer[0] > 0


def message_stacks_installed() -> bool:
    return any(_FORWARD_ATTR in vars(getattr(inkling2_loop_modeling, name)) for name in _LOOP_LAYER_CLASS_NAMES)


def apply_inkling2_message_stacks() -> None:
    """Idempotent. Called at load only when the switch is set, so a run without it patches nothing here. The switch is
    read again at each text-model forward. Called again after a later patch of the looped layers' forward, it puts the
    read back on top: below the lean residual's forward, which runs in upstream's place, the read would never run and
    the layer would take the read's two tensors as its messages and attention mask."""
    for name in _LOOP_LAYER_CLASS_NAMES:
        layer_class = getattr(inkling2_loop_modeling, name)
        if layer_class.forward is not vars(layer_class).get(_FORWARD_ATTR):
            # A read below this one finds its index popped and passes through.
            patch_layer_forward(layer_class, _reading_forward(layer_class.forward))
            setattr(layer_class, _FORWARD_ATTR, layer_class.forward)
        if not getattr(layer_class, _PATCHED_ATTR, False):
            # Either side of the block-chunks call: that one replaces the block states, this one the messages.
            layer_class.__call__ = _taking_read_inputs(layer_class.__call__)
            setattr(layer_class, _PATCHED_ATTR, True)
    message_input = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    if not getattr(message_input, _PATCHED_ATTR, False):
        message_input.__call__ = _deferring_message_call(message_input.__call__)
        setattr(message_input, _PATCHED_ATTR, True)
    text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if not getattr(text_model, _PATCHED_ATTR, False):
        patch_layer_forward(text_model, _scoped_text_forward(text_model.forward))
        setattr(text_model, _PATCHED_ATTR, True)
