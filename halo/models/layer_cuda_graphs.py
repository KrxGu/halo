"""Opt-in CUDA graphs over a decoder layer's forward and backward, one graph pair per call signature (tree structure,
tensor shapes, dtypes and grad flags, other leaves' values). A backward graph reads its forward graph's latest replay, so
a graph runs with grad only inside a checkpoint's recompute, or without grad; any other call runs eagerly."""

from __future__ import annotations

import functools
import gc
import logging
from collections.abc import Callable

import torch
import torch.nn as nn
from torch.utils._pytree import TreeSpec, tree_flatten, tree_unflatten
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing import _declares_non_reentrant, in_backward_pass, patch_layer_forward
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# Calls a signature runs eagerly before its capture: the first ones compile and autotune kernels, which a capture
# cannot do.
CAPTURE_AFTER_CALLS = 1
_CAPTURE_WARMUP_ITERS = 3
_HASHABLE_LEAVES = (bool, int, float, str)

# Class -> its forward before this module patched it.
_original_forwards: dict[type, Callable] = {}
_warned_non_reentrant: list[bool] = []


# Set per step by SkipRecompute under HALO_STEP_SPEEDUPS=auto, which decides where graphs pay off.
auto_graphs = [False]


def layer_cuda_graphs_enabled() -> bool:
    return env_flag("HALO_LAYER_CUDA_GRAPHS") or auto_graphs[0]


def release_layer_cuda_graphs(layers) -> None:
    """Drop the layers' graphs and their private memory pools."""
    for layer in layers:
        if hasattr(layer, "_cuda_graphs"):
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
    def is_keyable(self) -> bool:
        return all(isinstance(value, (*_HASHABLE_LEAVES, type(None))) for value in self.constants)


class LayerCudaGraphs:
    """The graphs of one layer instance: a graphed callable per signature, ``None`` where a signature runs eagerly."""

    def __init__(self, layer: nn.Module):
        self.layer = layer
        self.graphed: dict[tuple, Callable | None] = {}
        self.calls: dict[tuple, int] = {}

    def run(self, forward: Callable, args: tuple, kwargs: dict):
        leaves, spec = tree_flatten((args, kwargs))
        signature = _Signature(leaves, spec)
        if not (signature.is_keyable and self._is_graphable(signature)):
            return forward(self.layer, *args, **kwargs)
        graphed = self.graphed.get(signature.key, False)
        if graphed is False:
            self.calls[signature.key] = self.calls.get(signature.key, 0) + 1
            if self.calls[signature.key] <= CAPTURE_AFTER_CALLS:
                return forward(self.layer, *args, **kwargs)
            graphed = self.graphed[signature.key] = self._capture(forward, signature)
        if graphed is None:
            return forward(self.layer, *args, **kwargs)
        return self._replay(graphed, signature)

    def _is_graphable(self, signature: _Signature) -> bool:
        checkpoint = getattr(self.layer, "_gradient_checkpointing_func", None)
        if checkpoint is not None and _declares_non_reentrant(checkpoint):
            # A non-reentrant recompute stops its forward early with an exception a capture cannot survive.
            if not _warned_non_reentrant:
                _warned_non_reentrant.append(True)
                logger.warning("HALO_LAYER_CUDA_GRAPHS needs use_reentrant=True checkpointing; layers run eagerly.")
            return False
        return (
            self.layer.training
            and (not torch.is_grad_enabled() or in_backward_pass())
            and any(t.is_cuda for t in signature.tensors)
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
    def _replay(graphed: Callable, signature: _Signature):
        inputs = [_CloneGradient.apply(t) if t.requires_grad else t for t in signature.tensors]
        output = graphed(*inputs)
        if isinstance(output, tuple):
            return tuple(t.clone() for t in output)
        return output.clone()


def _graphed_forward(original: Callable) -> Callable:
    """``original`` with a layer's graphs consulted first; a layer without ``_cuda_graphs``, or a run with the flag off
    at this call, runs ``original``."""

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        graphs = getattr(self, "_cuda_graphs", None)
        if graphs is None or not layer_cuda_graphs_enabled():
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
