"""The switches of the layer CUDA graphs, per process and per step, apart from the graphs themselves so code inside a
layer can tell whether its calls may be captured or replayed."""

from __future__ import annotations

from halo.env import env_flag

# Set per step by SkipRecompute under HALO_STEP_SPEEDUPS=auto, which decides where graphs pay off.
auto_graphs = [False]
# Whether layers left unchecked take per-call graphs. Set by SkipRecompute for a graphed trial or by the trainer under
# ``HALO_FULL_LAYER_GRAPHS``.
full_graphs = [False]


def layer_cuda_graphs_enabled() -> bool:
    return env_flag("HALO_LAYER_CUDA_GRAPHS") or auto_graphs[0]


def full_layer_graphs_requested() -> bool:
    return env_flag("HALO_FULL_LAYER_GRAPHS")
