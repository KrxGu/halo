"""Skipping recompute unchecks the layers whose measured saved sets fit the free memory, smallest first, and never
unchecks one when the measured peak already fills the budget."""

import pytest
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.skip_recompute import BUDGET_FRACTION, SkipRecompute


def _policy(saved: dict[int, int]) -> SkipRecompute:
    policy = SkipRecompute.__new__(SkipRecompute)
    policy.layers = [GradientCheckpointingLayer() for _ in range(4)]
    policy.saved = saved
    return policy


def test_unchecks_the_smallest_layers_that_fit():
    policy = _policy({0: 5, 1: 1, 2: 2, 3: 4})
    policy._decide(peak=int(10 * BUDGET_FRACTION) - 3, total=10)
    assert policy.unchecked == {1, 2}
    policy._set(policy.unchecked)
    assert [layer.gradient_checkpointing for layer in policy.layers] == [True, False, False, True]


def test_unchecks_nothing_when_the_peak_fills_the_budget():
    policy = _policy({0: 1, 1: 1, 2: 1, 3: 1})
    policy._decide(peak=int(10 * BUDGET_FRACTION), total=10)
    assert policy.unchecked == set()


def test_graphs_fit_when_their_scaled_saved_sets_fit_the_free_memory():
    policy = _policy({0: 3, 1: 3})
    policy.free, policy.measured_tokens = 4, 4096
    assert not policy._graphs_fit(4096)  # 6 > 4
    assert policy._graphs_fit(2048)  # 3 <= 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
