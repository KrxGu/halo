"""Inkling-2-Mini's checkpointed layers take the block states as the tensors they are made of, so a checkpoint keeps
references to hidden states that exist anyway instead of its own stacked copy (``HALO_BLOCK_CHUNKS``). The layer stacks
them again inside the checkpoint, where the result lives for one call. On by default; ``HALO_BLOCK_CHUNKS=0`` turns it
off (read at each call, and at load, where off patches nothing)."""

from __future__ import annotations

import functools

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward

_LAYER_CLASS_NAMES = (
    "Inkling2LoopFullDecoderLayer",
    "Inkling2LoopSlidingDecoderLayer",
    "Inkling2LoopFullLoopDecoderLayer",
    "Inkling2LoopSlidingLoopDecoderLayer",
)
_CHUNKS_KWARG = "_block_chunks"
_PATCHED_ATTR = "_block_chunks_patched"


class _BlockTracker:
    """What the current text-model forward's block states are made of, learned from the layer calls it sees in order:
    the model appends the input hidden state of the layer that just ran to its block states, or leaves them as they
    were, or (a later loop pass) returns to the states it had before the loop."""

    def __init__(self):
        self.verified = False
        self.checked = False
        self.reset()

    def reset(self) -> None:
        self.last_block: torch.Tensor | None = None
        self.last_hidden: torch.Tensor | None = None
        self.current: tuple[torch.Tensor, ...] = ()
        self.pinned: torch.Tensor | None = None
        self.pinned_chunks: tuple[torch.Tensor, ...] = ()

    def observe(self, layer, hidden: torch.Tensor, block_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The tensors that stack to ``block_states`` for this layer call, which is then the latest call."""
        if block_states.shape[-2] == 0:
            self.reset()
            chunks: tuple[torch.Tensor, ...] = ()
        elif block_states is self.last_block:
            chunks = self.current
        elif block_states is self.pinned:
            chunks = self.pinned_chunks
        else:
            chunks = (*self.current, self.last_hidden)
            if sum(_width(chunk, hidden) for chunk in chunks) != block_states.shape[-2]:
                chunks = (block_states,)
        if self.pinned is None and type(layer).__name__.endswith("LoopDecoderLayer"):
            self.pinned, self.pinned_chunks = block_states, chunks
        self.last_block, self.last_hidden, self.current = block_states, hidden, chunks
        return chunks


def _width(chunk: torch.Tensor, hidden: torch.Tensor) -> int:
    return chunk.shape[-2] if chunk.dim() == hidden.dim() + 1 else 1


def _stack(chunks, hidden: torch.Tensor) -> torch.Tensor:
    return torch.cat([c if c.dim() == hidden.dim() + 1 else c.unsqueeze(-2) for c in chunks], dim=-2)


tracker = _BlockTracker()


def block_chunks_enabled() -> bool:
    return env_flag("HALO_BLOCK_CHUNKS", True)


def _tracked_call(call):
    @functools.wraps(call)
    def tracked(self, hidden, block_states, *rest, **kwargs):
        if not block_chunks_enabled() or not isinstance(block_states, torch.Tensor):
            return call(self, hidden, block_states, *rest, **kwargs)
        chunks = tracker.observe(self, hidden, block_states)
        if chunks and self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            if not tracker.verified:
                tracker.checked = True
            if not tracker.verified and not torch.equal(_stack(chunks, hidden), block_states):
                raise RuntimeError(
                    "HALO_BLOCK_CHUNKS tracked block states that differ from the model's own: set it to 0 for this model."
                )
            return call(self, hidden, *chunks, *rest, **{**kwargs, _CHUNKS_KWARG: len(chunks)})
        return call(self, hidden, block_states, *rest, **kwargs)

    return tracked


def _chunked_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden, *rest, **kwargs):
        chunks = kwargs.pop(_CHUNKS_KWARG, 0)
        if chunks:
            rest = (_stack(rest[:chunks], hidden), *rest[chunks:])
        return upstream(self, hidden, *rest, **kwargs)

    return forward


def _clearing_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        try:
            output = upstream(self, *args, **kwargs)
        except BaseException:
            tracker.reset()
            raise
        tracker.verified = tracker.verified or tracker.checked
        tracker.reset()
        return output

    return forward


def apply_inkling2_block_chunks() -> None:
    """Idempotent. Called at load unless ``HALO_BLOCK_CHUNKS`` is off, so a run with it off patches nothing here."""
    for name in _LAYER_CLASS_NAMES:
        layer_class = getattr(inkling2_loop_modeling, name)
        if getattr(layer_class, _PATCHED_ATTR, False):
            continue
        patch_layer_forward(layer_class, _chunked_forward(layer_class.forward))
        layer_class.__call__ = _tracked_call(layer_class.__call__)
        setattr(layer_class, _PATCHED_ATTR, True)
    text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    if not getattr(text_model, _PATCHED_ATTR, False):
        text_model.forward = _clearing_forward(text_model.forward)
        setattr(text_model, _PATCHED_ATTR, True)
