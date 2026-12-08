"""Opt-in CUDA graphs over a decoder layer's forward and backward, one graph pair per call signature (tree structure,
tensor shapes, dtypes and grad flags, other leaves' values). A backward graph reads its forward graph's latest replay, so
a signature's graph runs with grad only inside a checkpoint's recompute, or without grad; any other call runs eagerly.
With full graphs on, a layer left unchecked instead takes one graph pair per call of a step (a looped layer's passes
each get their own, so no replay overwrites what an earlier pass's backward still reads), keeping its forward's
saved set in that pair's pool.

A graph's backward hands back its static gradient buffers, and autograd adopts a step's first gradient of a parameter as
its ``.grad`` without a copy, so a later backward replay of the same graph would overwrite ``.grad`` before adding to it
(``HALO_GRAPH_GRAD_COPY``, on by default, guards both paths). On the checkpointed path one signature's graph replays
several times in one backward (a looped layer's passes), so a per-parameter hook copies the first gradient. On the
full-graph path each call has its own graph, which replays once per backward, so only a later micro-batch can overwrite:
the layer's first call of each forward pass copies a ``.grad`` still present, and no hook runs on that path."""

from __future__ import annotations

import functools
import gc
import logging
import weakref
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils._pytree import TreeSpec, tree_flatten, tree_map_only, tree_unflatten
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing import declares_non_reentrant, in_backward_pass, patch_layer_forward
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# Calls a signature runs eagerly before its capture: the first ones compile and autotune kernels, which a capture
# cannot do.
CAPTURE_AFTER_CALLS = 1
_CAPTURE_WARMUP_ITERS = 3
_HASHABLE_LEAVES = (bool, int, float, str)
# Calls of one layer in one step that get their own graph pair; a layer called more often (or forwards that never meet
# a backward) runs the rest eagerly instead of capturing without end.
MAX_FULL_CALLS_PER_LAYER = 16

# Class -> its forward before this module patched it.
_original_forwards: dict[type, Callable] = {}
_warned_non_reentrant: list[bool] = []


# Set per step by SkipRecompute under HALO_STEP_SPEEDUPS=auto, which decides where graphs pay off.
auto_graphs = [False]
# Whether layers left unchecked take per-call graphs. Set by SkipRecompute for a graphed trial or by the trainer under
# ``HALO_FULL_LAYER_GRAPHS``.
full_graphs = [False]
# Backward passes begun so far; a layer's call counter restarts when it changes, i.e. at the first forward after one.
_backward_epoch = [0]


def layer_cuda_graphs_enabled() -> bool:
    return env_flag("HALO_LAYER_CUDA_GRAPHS") or auto_graphs[0]


def grad_copy_enabled() -> bool:
    return env_flag("HALO_GRAPH_GRAD_COPY", default=True)


def full_layer_graphs_requested() -> bool:
    return env_flag("HALO_FULL_LAYER_GRAPHS")


def count_layer_graphs(layers) -> tuple[int, int]:
    """(graphed, eager) signatures over ``layers``: the eager ones failed their capture."""
    graphed = eager = 0
    for layer in layers:
        graphs = getattr(layer, "_cuda_graphs", None)
        if graphs is not None:
            graphed += sum(1 for value in graphs.graphed.values() if value is not None)
            eager += sum(1 for value in graphs.graphed.values() if value is None)
    return graphed, eager


def release_layer_cuda_graphs(layers) -> None:
    """Drop the layers' graphs and their private memory pools."""
    for layer in layers:
        if hasattr(layer, "_cuda_graphs"):
            for handle in layer._cuda_graphs.grad_hooks:
                handle.remove()
            layer._cuda_graphs = LayerCudaGraphs(layer)
    gc.collect()
    torch.cuda.empty_cache()


class _CloneGradient(torch.autograd.Function):
    """Identity whose backward copies the gradient out of a graph's static buffer, so a layer replayed again before
    autograd has summed this gradient (a looped layer's passes) cannot overwrite it."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad.clone()


class _ReplayGuard(torch.autograd.Function):
    """Identity on a per-call graph's output. Its backward refuses to run when the graph has replayed since this
    forward, as the saved set the backward graph reads is then another call's, and counts a backward pass begun."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, call: _CallGraph, ticket: int) -> torch.Tensor:
        ctx.call, ctx.ticket = call, ticket
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if ctx.call.replays != ctx.ticket:
            raise RuntimeError(
                "A layer's CUDA graph replayed again before the backward of its earlier forward ran, so its saved "
                "activations are overwritten. Unset HALO_FULL_LAYER_GRAPHS, or checkpoint the layer."
            )
        _backward_epoch[0] += 1
        return grad, None, None


class _BackwardMark(torch.autograd.Function):
    """Identity on an eagerly run full-graph call's output, so a step's backward is counted whether or not the call was
    replayed."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        _backward_epoch[0] += 1
        return grad


def _count_backward(tensor: torch.Tensor) -> torch.Tensor:
    return _BackwardMark.apply(tensor) if tensor.requires_grad else tensor


class _CallGraph:
    """A graphed callable of one layer call, and how often its forward has replayed."""

    def __init__(self, graphed: Callable):
        self.graphed = graphed
        self.replays = 0


class _GraphedCall(nn.Module):
    """One signature's layer call over its tensor leaves, as a module ``make_graphed_callables`` can capture."""

    def __init__(self, layer: nn.Module, forward: Callable, spec: TreeSpec, slots: tuple[bool, ...], constants: list):
        super().__init__()
        self.layer = layer
        self._forward = forward
        self._spec = spec
        self._slots = slots
        self._constants = constants

    def forward(self, *tensors: torch.Tensor):
        supplied = iter(tensors)
        constants = iter(self._constants)
        leaves = [next(supplied) if is_tensor else next(constants) for is_tensor in self._slots]
        args, kwargs = tree_unflatten(leaves, self._spec)
        return self._forward(self.layer, *args, **kwargs)


class _Signature:
    """A call's key and what rebuilds it: the leaves' tensor slots, the other leaves' values, the tree structure."""

    def __init__(self, leaves: list, spec: TreeSpec):
        self.spec = spec
        self.slots = tuple(isinstance(leaf, torch.Tensor) for leaf in leaves)
        self.tensors = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        self.constants = [leaf for leaf in leaves if not isinstance(leaf, torch.Tensor)]
        self.key = (
            spec,
            tuple(
                (tuple(leaf.shape), leaf.dtype, leaf.device, leaf.requires_grad) if is_tensor else leaf
                for leaf, is_tensor in zip(leaves, self.slots, strict=True)
            ),
        )

    @property
    def has_cuda_tensor(self) -> bool:
        return any(t.is_cuda for t in self.tensors)

    @property
    def is_keyable(self) -> bool:
        return all(isinstance(value, (*_HASHABLE_LEAVES, type(None))) for value in self.constants)


class LayerCudaGraphs:
    """The graphs of one layer instance: a graphed callable per signature, ``None`` where a signature runs eagerly."""

    def __init__(self, layer: nn.Module):
        self.layer = layer
        self.graphed: dict[tuple, Callable | None] = {}
        self.calls: dict[tuple, int] = {}
        self._epoch = -1
        self._call = 0
        self._counts_expert_load: bool | None = None
        self._full_capture_failed = False
        self._params: list[nn.Parameter] | None = None
        self.grad_hooks: list = []

    def run(self, forward: Callable, args: tuple, kwargs: dict):
        leaves, spec = tree_flatten((args, kwargs))
        signature = _Signature(leaves, spec)
        if not signature.is_keyable:
            return forward(self.layer, *args, **kwargs)
        if self._is_full_call(signature):
            call = self._next_call()
            if call == 1:
                self._detach_adopted_gradients()
            graphed = None
            if call <= MAX_FULL_CALLS_PER_LAYER:
                graphed = self._graphed_for((call, signature.key), forward, signature, per_call=True)
            if graphed is None:
                return tree_map_only(torch.Tensor, _count_backward, forward(self.layer, *args, **kwargs))
            return self._replay_full(graphed, signature)
        if not (layer_cuda_graphs_enabled() and self._is_graphable(signature)):
            return forward(self.layer, *args, **kwargs)
        graphed = self._graphed_for(signature.key, forward, signature)
        if graphed is None:
            return forward(self.layer, *args, **kwargs)
        if not self.grad_hooks and grad_copy_enabled():
            self._hook_first_gradients()
        return self._replay(graphed, signature)

    def _trainable_params(self) -> list[nn.Parameter]:
        if self._params is None:
            self._params = [param for param in self.layer.parameters() if param.requires_grad]
        return self._params

    def _hook_first_gradients(self) -> None:
        """Hook each trainable parameter so a gradient reaching an empty ``.grad`` is a copy, not the graph's static
        buffer, which the signature's next backward replay (a looped layer's next pass, the next micro-batch) would
        overwrite before adding to it. A ``.grad`` already present is added to in place, so the hook leaves it alone."""
        self.grad_hooks = [
            param.register_hook(functools.partial(_copy_if_first, weakref.ref(param)))
            for param in self._trainable_params()
        ]

    def _detach_adopted_gradients(self) -> None:
        """Before a forward pass of the full-graph path: drop the checkpointed path's hooks (each costs a Python call per
        parameter per backward) and copy any ``.grad`` still present, which may be a per-call graph's static buffer
        adopted by an earlier micro-batch's backward that this pass's replay would overwrite. After ``zero_grad`` every
        ``.grad`` is ``None`` and nothing is copied."""
        if self.grad_hooks:
            for handle in self.grad_hooks:
                handle.remove()
            self.grad_hooks = []
        if not grad_copy_enabled():
            return
        for param in self._trainable_params():
            if param.grad is not None:
                param.grad = param.grad.clone()

    def _graphed_for(
        self, key: tuple, forward: Callable, signature: _Signature, per_call: bool = False
    ) -> Callable | _CallGraph | None:
        """The graphed callable under ``key``, captured on its call after the first; ``None`` runs the call eagerly."""
        graphed = self.graphed.get(key, False)
        if graphed is False:
            self.calls[key] = self.calls.get(key, 0) + 1
            if self.calls[key] <= CAPTURE_AFTER_CALLS:
                return None
            # The calls of one layer run the same kernels, so one that failed to capture predicts the rest.
            graphed = None if per_call and self._full_capture_failed else self._capture(forward, signature)
            if per_call:
                self._full_capture_failed = self._full_capture_failed or graphed is None
                graphed = None if graphed is None else _CallGraph(graphed)
            self.graphed[key] = graphed
        return graphed

    def _next_call(self) -> int:
        """This call's 1-based position among the layer's full-graph calls since the last backward began."""
        if self._epoch != _backward_epoch[0]:
            self._epoch, self._call = _backward_epoch[0], 0
        self._call += 1
        return self._call

    def _is_full_call(self, signature: _Signature) -> bool:
        """A grad-enabled forward of a layer left unchecked, outside backward. A layer with an expert-load counter stays
        eager: the counter's update is Python state a capture would freeze."""
        return (
            full_graphs[0]
            and self.layer.training
            and torch.is_grad_enabled()
            and not in_backward_pass()
            and not getattr(self.layer, "gradient_checkpointing", False)
            and signature.has_cuda_tensor
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and not self._has_expert_load_counter()
        )

    def _has_expert_load_counter(self) -> bool:
        if self._counts_expert_load is None:
            self._counts_expert_load = any(
                getattr(module, BALANCING_BIASES_ATTR, None) is not None for module in self.layer.modules()
            )
        return self._counts_expert_load

    def _is_graphable(self, signature: _Signature) -> bool:
        checkpoint = getattr(self.layer, "_gradient_checkpointing_func", None)
        if checkpoint is not None and declares_non_reentrant(checkpoint):
            # A non-reentrant recompute stops its forward early with an exception a capture cannot survive.
            if not _warned_non_reentrant:
                _warned_non_reentrant.append(True)
                logger.warning("HALO_LAYER_CUDA_GRAPHS needs use_reentrant=True checkpointing; layers run eagerly.")
            return False
        return (
            self.layer.training
            and (not torch.is_grad_enabled() or in_backward_pass())
            and signature.has_cuda_tensor
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )

    def _capture(self, forward: Callable, signature: _Signature) -> Callable | None:
        """The graphed callable for ``signature``, or ``None`` after a capture failure, which also stops that signature
        from retrying. The sample inputs copy the live ones, so the warm-up and capture touch no live tensor."""
        call = _GraphedCall(self.layer, forward, signature.spec, signature.slots, signature.constants)
        call.train(self.layer.training)
        samples = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in signature.tensors)
        try:
            with torch.enable_grad(), torch.inference_mode(False):
                graphed = torch.cuda.make_graphed_callables(
                    call, samples, num_warmup_iters=_CAPTURE_WARMUP_ITERS, allow_unused_input=True
                )
        except Exception as error:
            logger.warning(
                f"{type(self.layer).__name__}: CUDA graph capture failed, running this call signature eagerly: "
                f"{type(error).__name__}: {error}",
                exc_info=True,
            )
            return None
        return graphed

    @staticmethod
    def _replay_full(call: _CallGraph, signature: _Signature):
        """A per-call replay with grad: the forward keeps its saved set in the graph's pool for the backward graph."""
        inputs = [_CloneGradient.apply(t) if t.requires_grad else t for t in signature.tensors]
        call.replays += 1
        output = call.graphed(*inputs)
        ticket = call.replays
        if isinstance(output, tuple):
            return tuple(_guarded(t.clone(), call, ticket) for t in output)
        return _guarded(output.clone(), call, ticket)

    @staticmethod
    def _replay(graphed: Callable, signature: _Signature):
        inputs = [_CloneGradient.apply(t) if t.requires_grad else t for t in signature.tensors]
        output = graphed(*inputs)
        if isinstance(output, tuple):
            return tuple(t.clone() for t in output)
        return output.clone()


def _copy_if_first(param_ref: weakref.ref, grad: torch.Tensor) -> torch.Tensor:
    param = param_ref()
    return grad.clone() if param is not None and param.grad is None else grad


def _guarded(tensor: torch.Tensor, call: _CallGraph, ticket: int) -> torch.Tensor:
    return _ReplayGuard.apply(tensor, call, ticket) if tensor.requires_grad else tensor


def _graphed_forward(original: Callable) -> Callable:
    """``original`` with a layer's graphs consulted first; a layer without ``_cuda_graphs``, or a run with the flag off
    at this call, runs ``original``."""

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        graphs = getattr(self, "_cuda_graphs", None)
        if graphs is None or not (layer_cuda_graphs_enabled() or full_graphs[0]):
            return original(self, *args, **kwargs)
        return graphs.run(original, args, kwargs)

    forward._cuda_graphed = True
    return forward


def install_layer_cuda_graphs(model: nn.Module) -> int:
    """Graph every ``GradientCheckpointingLayer`` of ``model`` and return how many. Raises on a multi-process run,
    whose FSDP2 hooks, collectives and expert dispatch a captured layer cannot replay, and on a model with no such
    layer. A class's forward is patched once, so the layers of a patched class all take graphs."""
    if get_global_world_size() > 1:
        raise RuntimeError(
            f"HALO_LAYER_CUDA_GRAPHS captures a layer's launches on one process; this run has world size "
            f"{get_global_world_size()}. Unset it, or run on one GPU."
        )
    layers = [module for module in model.modules() if isinstance(module, GradientCheckpointingLayer)]
    if not layers:
        raise RuntimeError(
            f"HALO_LAYER_CUDA_GRAPHS found no GradientCheckpointingLayer in {type(model).__name__} to graph."
        )
    for layer in layers:
        cls = type(layer)
        if cls not in _original_forwards:
            _original_forwards[cls] = cls.forward
            patch_layer_forward(cls, _graphed_forward(cls.forward))
        layer._cuda_graphs = LayerCudaGraphs(layer)
    logger.info(f"CUDA graphs over {len(layers)} decoder layers ({len({type(layer) for layer in layers})} classes)")
    return len(layers)
