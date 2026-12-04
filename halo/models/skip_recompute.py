"""Opt-in (``HALO_SKIP_RECOMPUTE``): leave decoder layers unchecked where measured free memory holds their saved
activations, so their forward is not run again in backward. Checkpointing is a flag per layer module, so a looped layer
(Inkling-2-Mini) is unchecked on every pass and keeps one activation set per pass, which is what its measured recompute
bytes sum. A step larger than any measured runs fully checkpointed first and reads its peak; a step that runs out of
memory with layers unchecked is redone fully checkpointed and the policy stays off."""

from __future__ import annotations

import functools
import gc
import logging
from collections.abc import Callable

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import plan_layers

logger = logging.getLogger(__name__)

# Device share the peak plus the saved sets may fill; the rest is the allocator's fragmentation and non-torch memory.
BUDGET_FRACTION = 0.8


def skip_recompute_enabled() -> bool:
    return env_flag("HALO_SKIP_RECOMPUTE")


class SkipRecompute:
    def __init__(self, model: torch.nn.Module):
        self.layers: list[GradientCheckpointingLayer] = plan_layers(model)
        self.unchecked: set[int] = set()
        self.saved: dict[int, int] = {}
        self.measured_tokens = 0
        self.measuring = False
        self.disabled = not self.layers
        self._wrapped = False

    def run(self, step: Callable, tokens: int, zero_grad: Callable):
        """``step()`` under the current policy; ``zero_grad`` clears a half-finished step's gradients."""
        if self.disabled or not skip_recompute_enabled() or not torch.cuda.is_available():
            self._set(set())
            return step()
        self._wrap()
        if tokens > self.measured_tokens:
            self._set(set())
            self.saved, self.measuring = {}, True
            torch.cuda.reset_peak_memory_stats()
            try:
                loss = step()
            finally:
                self.measuring = False
            self.measured_tokens = tokens
            self._decide(torch.cuda.max_memory_allocated(), torch.cuda.get_device_properties(0).total_memory)
            return loss
        self._set(self.unchecked)
        try:
            return step()
        except torch.OutOfMemoryError:
            logger.warning("Out of memory with layers unchecked: redoing the step fully checkpointed, policy off.")
        # Outside the handler: the exception's traceback holds the failed step's activations.
        self.disabled = True
        self._set(set())
        zero_grad()
        gc.collect()
        torch.cuda.empty_cache()
        return step()

    def _decide(self, peak: int, total: int) -> None:
        budget = int(total * BUDGET_FRACTION) - peak
        self.unchecked = set()
        for index in sorted(self.saved, key=self.saved.get):
            if self.saved[index] > budget:
                break
            budget -= self.saved[index]
            self.unchecked.add(index)
        logger.info(f"Skipping the recompute of {len(self.unchecked)} of {len(self.layers)} layers (peak {peak} B)")

    def _set(self, unchecked: set[int]) -> None:
        for index, layer in enumerate(self.layers):
            layer.gradient_checkpointing = index not in unchecked

    def _wrap(self) -> None:
        """Once, when checkpointing is enabled: each layer's checkpoint function sums what its recomputes leave
        allocated (the saved set) while a step is measured."""
        if self._wrapped:
            return
        self._wrapped = True
        for index, layer in enumerate(self.layers):
            checkpoint = layer._gradient_checkpointing_func
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            def counted(*call_args, **call_kwargs):
                if not (self.measuring and in_backward_pass()):
                    return function(*call_args, **call_kwargs)
                before = torch.cuda.memory_allocated()
                output = function(*call_args, **call_kwargs)
                self.saved[index] = self.saved.get(index, 0) + torch.cuda.memory_allocated() - before
                return output

            return checkpoint(counted, *args, **kwargs)

        return measuring
