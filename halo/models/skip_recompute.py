"""Leave decoder layers unchecked where measured free memory holds their saved activations, a looped layer's on every
pass, so their forward is not run again in backward (``HALO_SKIP_RECOMPUTE``, or ``HALO_STEP_SPEEDUPS``, on by default
for one CUDA process). A step larger than any measured runs fully checkpointed first; one that runs out of memory
unchecked is redone checkpointed, policy off. Under the automatic choice (``HALO_FULL_LAYER_GRAPHS=0`` opts out), the graphed trial leaves those layers
unchecked and replays them as per-call graphs, so no layer's forward runs twice or launches kernel by kernel.

``HALO_SKIP_REAL_PEAK`` (on by default; ``0`` turns it off) sizes the plan again from each eager skip step at the measured size: the
measuring step keeps every recompute's whole set and peaks above a real step (236 against 219.9 GiB at 4,096 x 12 on
a B300), so the room a real step leaves is spent on more layers, smallest first, until a step adds none. Only
``HALO_SKIP_REAL_PEAK_FILL`` of that room (0.95 by default) under a slack of its own, ``HALO_SKIP_REAL_PEAK_SLACK_GIB``
(8 GiB by default, against the first plan's 16), is filled; a re-planned step that still runs out of memory is redone fully checkpointed and the plan rolls back to the last one
a step ran under, rather than turning the policy off."""

from __future__ import annotations

import functools
import gc
import logging
import time
from collections.abc import Callable

import torch
from torch.utils.checkpoint import set_checkpoint_early_stop
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, env_float, env_str, parse_flag
from halo.models.gradient_checkpointing import in_backward_pass, sizing_kept_sets
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.layer_cuda_graphs import count_layer_graphs, release_layer_cuda_graphs
from halo.models.layer_graph_switches import auto_graphs, full_graphs, full_layer_graphs_requested
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# Device share the peak plus the saved sets may fill; the rest is the allocator's fragmentation and non-torch memory.
BUDGET_FRACTION = 0.8
# GiB left free when ``HALO_SKIP_SLACK_GIB`` is unset; on a card of 80 GiB or less the fixed share leaves more.
DEFAULT_SKIP_SLACK_GIB = 16.0
_GIB = 1 << 30
# Share of the room a real step leaves that a re-plan may fill (``HALO_SKIP_REAL_PEAK_FILL``).
DEFAULT_REAL_PEAK_FILL = 0.95
# GiB a re-plan leaves free (``HALO_SKIP_REAL_PEAK_SLACK_GIB``): less than the first plan's, since a re-planned step
# that runs out of memory rolls back instead of turning the policy off.
DEFAULT_REAL_PEAK_SLACK_GIB = 8.0


# A graphed step may be at most this factor slower than the best skip step and still be kept: it needs less CPU.
GRAPH_SLACK = 1.1
# Per-call graphs need no redo and less CPU, so they must not lose to the eager skip steps at all.
FULL_GRAPH_SLACK = 1.0


def step_speedups_auto() -> bool:
    """Per step size, skip-recompute, or layer graphs where a timed trial shows a gain. On by default for one CUDA
    process; ``HALO_STEP_SPEEDUPS=0`` turns it off, and any explicit ``HALO_SKIP_RECOMPUTE`` or
    ``HALO_LAYER_CUDA_GRAPHS`` replaces it."""
    choice = env_str("HALO_STEP_SPEEDUPS", "").strip()
    explicit = any(env_str(name, "").strip() for name in ("HALO_SKIP_RECOMPUTE", "HALO_LAYER_CUDA_GRAPHS"))
    if explicit or (choice and parse_flag(choice) is False):
        return False
    return torch.cuda.is_available() and get_global_world_size() == 1


def skip_budget(total: int) -> int:
    """The device bytes the measured peak plus the saved sets may fill: ``HALO_SKIP_SLACK_GIB`` above zero leaves that
    many GiB of ``total`` free, which holds on a large card where a fixed share of it would idle tens of GiB; ``0``,
    ``BUDGET_FRACTION`` of it. Unset, ``DEFAULT_SKIP_SLACK_GIB`` free or the fixed share, whichever fills more, so a
    card of 80 GiB or less keeps the share."""
    fixed_share = int(total * BUDGET_FRACTION)
    slack = env_float("HALO_SKIP_SLACK_GIB", None)
    if slack is None:
        return max(int(total - DEFAULT_SKIP_SLACK_GIB * _GIB), fixed_share)
    return int(total - slack * _GIB) if slack > 0 else fixed_share


def real_peak_enabled() -> bool:
    return env_flag("HALO_SKIP_REAL_PEAK", default=True)


def real_peak_fill() -> float:
    """Share of the measured room a re-plan fills, clamped to [0, 1]."""
    return min(max(env_float("HALO_SKIP_REAL_PEAK_FILL", DEFAULT_REAL_PEAK_FILL), 0.0), 1.0)


def real_peak_budget(total: int) -> int:
    """The device bytes a re-planned step's peak may reach: ``HALO_SKIP_REAL_PEAK_SLACK_GIB`` free (``0`` none), and
    never less than the first plan's ``skip_budget``."""
    slack = max(env_float("HALO_SKIP_REAL_PEAK_SLACK_GIB", DEFAULT_REAL_PEAK_SLACK_GIB), 0.0)
    return max(int(total - slack * _GIB), skip_budget(total))


def skip_recompute_enabled() -> bool:
    return env_flag("HALO_SKIP_RECOMPUTE") or step_speedups_auto()


class SkipRecompute:
    def __init__(self, model: torch.nn.Module):
        self.layers: list[GradientCheckpointingLayer] = plan_layers(model)
        self.unchecked: set[int] = set()
        self.saved: dict[int, int] = {}
        self.measured_tokens = 0
        self.free = 0
        self.plans: dict[int, dict] = {}
        self.measuring = False
        self.refining = False  # the next eager skip step at the measured size re-plans from its own peak
        self.last_good: set[int] | None = None  # the plan a step last ran under before a re-plan added layers
        self.disabled = not self.layers
        self._wrapped = False

    def run(self, step: Callable, tokens: int, zero_grad: Callable):
        """``step()`` under the current policy; ``zero_grad`` clears a half-finished step's gradients."""
        if not self._wrapped:  # the trainer has enabled checkpointing by now, on the layers that use it
            self.layers = [layer for layer in self.layers if layer.gradient_checkpointing]
            self.disabled = not self.layers
        if self.disabled or not skip_recompute_enabled() or not torch.cuda.is_available():
            if self._wrapped:
                self._set(set())
            full_graphs[0] = full_layer_graphs_requested()
            return step()
        self._wrap()
        if tokens > self.measured_tokens:
            self._graphs(False)  # pools held now would distort the measured peak and crowd the larger step
            self._set(set())
            self.saved, self.measuring = {}, True
            torch.cuda.reset_peak_memory_stats()
            sizing_kept_sets[0] = True
            try:
                # A non-reentrant recompute stops early, before the layer's saved set is complete.
                with set_checkpoint_early_stop(False):
                    loss = step()
            finally:
                self.measuring = sizing_kept_sets[0] = False
            self.measured_tokens = tokens
            if not self.saved:
                logger.warning("HALO_SKIP_RECOMPUTE measured no recompute: nothing is skipped.")
            self._decide(torch.cuda.max_memory_allocated(), torch.cuda.get_device_properties(0).total_memory)
            self.refining = real_peak_enabled() and bool(self.saved)
            self.last_good = None
            return loss
        if step_speedups_auto():
            return self._auto(step, tokens, zero_grad)
        return self._skip_step(step, zero_grad, tokens)

    def _skip_step(self, step: Callable, zero_grad: Callable, tokens: int = 0):
        # Under the automatic choice a skip step is the eager arm; an explicit switch asks for graphs on what it unchecks.
        self._graphs(False, full=full_layer_graphs_requested() and not step_speedups_auto())
        self._set(self.unchecked)
        # Only a step of the measured size: a smaller one peaks lower and would over-fill the largest.
        refining = self.refining and tokens == self.measured_tokens
        if refining:
            torch.cuda.reset_peak_memory_stats()
        try:
            loss = step()
        except torch.OutOfMemoryError:
            pass
        else:
            if refining:
                self._refine(torch.cuda.max_memory_allocated(), torch.cuda.get_device_properties(0).total_memory)
            return loss
        # Outside the handler: the exception's traceback holds the failed step's activations.
        if self.last_good is not None and self.last_good != self.unchecked:
            logger.warning(
                f"Out of memory with {len(self.unchecked)} layers unchecked after a re-plan: redoing the step fully "
                f"checkpointed and rolling back to the last plan a step ran under ({len(self.last_good)} unchecked)."
            )
            self.unchecked, self.refining = set(self.last_good), False
        else:
            logger.warning("Out of memory with layers unchecked: redoing the step fully checkpointed, policy off.")
            self.disabled = True
        self._set(set())
        zero_grad()
        gc.collect()
        torch.cuda.empty_cache()
        return step()

    def _auto(self, step: Callable, tokens: int, zero_grad: Callable):
        """Per step size: two timed skip steps, then, if the graphs fit the free memory, three timed graphed steps (a
        capture, two replays); the graphs stay unless they lose, else their pools are freed."""
        plan = self.plans.setdefault(tokens, {"skip": [], "graphs": [], "pick": None})
        mode = plan["pick"]
        if mode is None:
            if len(plan["skip"]) < 2:
                mode = "skip"
            elif len(plan["graphs"]) < 3 and self._graphs_fit(tokens):
                mode = "graphs"
                plan["full"] = env_flag("HALO_FULL_LAYER_GRAPHS", True) and bool(self.unchecked)
            else:
                slack = FULL_GRAPH_SLACK if plan.get("full") else GRAPH_SLACK
                won = plan["graphs"] and min(plan["graphs"][-2:]) <= slack * min(plan["skip"])
                mode = plan["pick"] = "graphs" if won else "skip"
        graphed = mode == "graphs"
        if graphed:
            full = plan.get("full", False)
            self._graphs(True, full=full)
            self._set(self.unchecked if full else set())
        go = step if graphed else functools.partial(self._skip_step, step, zero_grad, tokens)
        if plan["pick"]:
            return go()
        failed = False
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss = go()
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            failed = True
        if failed:  # outside the handler, as in _skip_step
            logger.warning("Out of memory in a graphed step: graphs off for this step size, step redone.")
            plan["pick"] = "skip"
            zero_grad()
            return self._skip_step(step, zero_grad)
        plan[mode].append(time.perf_counter() - start)
        return loss

    def _graphs_fit(self, tokens: int) -> bool:
        """A graphed step's pools hold about the layers' saved sets (scaled to this size) on top of the peak."""
        return sum(self.saved.values()) * tokens <= self.free * self.measured_tokens

    def _pick_message(self, tokens: int, plan: dict) -> str:
        graphed, eager = count_layer_graphs(self.layers)
        return (
            f"Step speedups at {tokens} tokens: {plan['pick']}"
            f"{' (per-call graphs on the unchecked layers)' if plan['pick'] == 'graphs' and plan.get('full') else ''}; "
            f"skip {plan['skip']} s, graphs {plan['graphs']} s; {graphed} graphs captured, {eager} signatures eager"
        )

    def _graphs(self, on: bool, full: bool = False) -> None:
        """Layer graphs on or off for the next step; ``full`` also graphs the unchecked layers per call. A change of
        either frees every pool, as the old ones would sit unused beside the new."""
        if (auto_graphs[0] and not on) or full_graphs[0] != full:
            release_layer_cuda_graphs(self.layers)
        auto_graphs[0] = on and step_speedups_auto()
        full_graphs[0] = full

    def _decide(self, peak: int, total: int) -> None:
        budget = self.free = skip_budget(total) - peak
        self.unchecked = set()
        for index in sorted(self.saved, key=self.saved.get):
            if self.saved[index] > budget:
                break
            budget -= self.saved[index]
            self.unchecked.add(index)
        logger.info(f"Skipping the recompute of {len(self.unchecked)} of {len(self.layers)} layers (peak {peak} B)")

    def _refine(self, peak: int, total: int) -> None:
        """A real step's ``peak`` holds the unchecked layers' sets already; one more set adds at most its size, so the
        layers still checked whose sets fit ``real_peak_fill()`` of ``real_peak_budget`` less that peak are unchecked too,
        smallest first. The plan this step ran under is kept: a step that then runs out of memory is redone
        checkpointed and rolls back to it."""
        room = int(max(real_peak_budget(total) - peak, 0) * real_peak_fill())
        added = set()
        for index in sorted(set(self.saved) - self.unchecked, key=self.saved.get):
            if self.saved[index] > room:
                break
            room -= self.saved[index]
            added.add(index)
        if added:
            self.last_good = set(self.unchecked)
        self.unchecked |= added
        self.refining = bool(added)
        logger.info(
            f"Skipping the recompute of {len(self.unchecked)} of {len(self.layers)} layers "
            f"(peak {peak} B, real step; {len(added)} more)"
        )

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
