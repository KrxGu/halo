"""Skipping recompute unchecks the layers whose measured saved sets fit the free memory, smallest first, and never
unchecks one when the measured peak already fills the budget."""

import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.skip_recompute as skip_recompute
from halo.models.skip_recompute import BUDGET_FRACTION, SkipRecompute, skip_budget, step_speedups_auto


def _policy(saved: dict[int, int]) -> SkipRecompute:
    policy = SkipRecompute.__new__(SkipRecompute)
    policy.layers = [GradientCheckpointingLayer() for _ in range(4)]
    policy.saved = saved
    policy.unchecked, policy.plans, policy.disabled, policy.refining = set(), {}, False, False
    policy.last_good = None
    policy.saved_calls, policy.unchecked_calls, policy.last_good_calls = {}, set(), set()
    policy.passes, policy._live_calls, policy._calls, policy._hooked = {}, frozenset(), {}, set()
    return policy


def _cuda(monkeypatch, present=True, world_size=1):
    for name in ("HALO_STEP_SPEEDUPS", "HALO_SKIP_RECOMPUTE", "HALO_LAYER_CUDA_GRAPHS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: present)
    monkeypatch.setattr(skip_recompute, "get_global_world_size", lambda: world_size)
    for name in ("synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)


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


_GIB = 1 << 30


def test_the_budget_is_the_fixed_share_when_the_slack_is_off(monkeypatch):
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "0")
    assert skip_budget(100 * _GIB) == int(100 * _GIB * BUDGET_FRACTION)
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "12")
    assert skip_budget(100 * _GIB) == 88 * _GIB
    for off in ("0", "-3"):
        monkeypatch.setenv("HALO_SKIP_SLACK_GIB", off)
        assert skip_budget(100 * _GIB) == int(100 * _GIB * BUDGET_FRACTION)


def test_the_slack_is_on_by_default_and_never_below_the_fixed_share(monkeypatch):
    """Unset: 16 GiB free on a large card (the B300's 267.7 GiB), the fixed share where that leaves more free."""
    monkeypatch.delenv("HALO_SKIP_SLACK_GIB", raising=False)
    big = int(267.7 * _GIB)
    assert skip_budget(big) == int(big - 16 * _GIB) > int(big * BUDGET_FRACTION)
    for small in (80 * _GIB, 40 * _GIB):
        assert skip_budget(small) == int(small * BUDGET_FRACTION)
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "not a number")
    assert skip_budget(big) == int(big - 16 * _GIB)


def test_a_fixed_slack_unchecks_layers_the_fixed_share_leaves_checked(monkeypatch):
    """The B300 case: a 267.7 GiB card, a 236 GiB measuring peak and 16 GiB of layers' sets."""
    total, peak = int(267.7 * _GIB), 236 * _GIB
    saved = {index: 5 * _GIB for index in range(4)}
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "0")
    fixed_share = _policy(dict(saved))
    fixed_share._decide(peak=peak, total=total)
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "12")
    slack = _policy(dict(saved))
    slack._decide(peak=peak, total=total)
    assert fixed_share.unchecked == set()
    assert slack.unchecked == {0, 1, 2}  # 267.7 - 12 - 236 = 19.7 GiB holds three 5 GiB sets, not four
    assert slack.free == int(total - 12 * _GIB) - peak


def test_graphs_fit_when_their_scaled_saved_sets_fit_the_free_memory():
    policy = _policy({0: 3, 1: 3})
    policy.free, policy.measured_tokens = 4, 4096
    assert not policy._graphs_fit(4096)  # 6 > 4
    assert policy._graphs_fit(2048)  # 3 <= 4


@pytest.mark.parametrize(
    ("env", "present", "world_size", "expected"),
    [
        ({}, True, 1, True),
        ({"HALO_STEP_SPEEDUPS": "auto"}, True, 1, True),
        ({"HALO_STEP_SPEEDUPS": "0"}, True, 1, False),
        ({"HALO_STEP_SPEEDUPS": "off"}, True, 1, False),
        ({"HALO_SKIP_RECOMPUTE": "0"}, True, 1, False),
        ({"HALO_SKIP_RECOMPUTE": "1"}, True, 1, False),
        ({"HALO_LAYER_CUDA_GRAPHS": "1"}, True, 1, False),
        ({}, False, 1, False),
        ({}, True, 2, False),
    ],
)
def test_the_automatic_choice_is_on_for_one_cuda_process_unless_turned_off_or_replaced(
    monkeypatch, env, present, world_size, expected
):
    _cuda(monkeypatch, present, world_size)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert step_speedups_auto() is expected


@pytest.mark.parametrize("cuda", [True, False])
def test_a_model_without_checkpointing_is_left_alone(monkeypatch, cuda):
    _cuda(monkeypatch, cuda)
    policy = _policy({})
    policy._wrapped, policy.measured_tokens = False, 0
    assert policy.run(lambda: "loss", 8, None) == "loss"
    assert not any(layer.gradient_checkpointing for layer in policy.layers)


def _step_that_runs_out_of_memory(times: int):
    calls = []

    def step():
        calls.append(1)
        if len(calls) <= times:
            raise torch.OutOfMemoryError("out of memory")
        return "loss"

    return step, calls


def test_a_skip_trial_that_runs_out_of_memory_is_redone_fully_checkpointed(monkeypatch):
    _cuda(monkeypatch)
    policy = _policy({0: 1})
    step, calls = _step_that_runs_out_of_memory(1)
    assert policy._auto(step, 4096, lambda: None) == "loss"
    assert len(calls) == 2 and policy.disabled
    assert all(layer.gradient_checkpointing for layer in policy.layers)


def test_a_graph_trial_that_runs_out_of_memory_is_redone_without_graphs(monkeypatch):
    _cuda(monkeypatch)
    policy = _policy({0: 1})
    policy.free, policy.measured_tokens = 10, 4096
    policy.plans[4096] = {"skip": [1.0, 1.0], "graphs": [], "pick": None}
    step, calls = _step_that_runs_out_of_memory(1)
    cleared = []
    assert policy._auto(step, 4096, lambda: cleared.append(1)) == "loss"
    assert len(calls) == 2 and cleared and policy.plans[4096]["pick"] == "skip"
    assert not skip_recompute.auto_graphs[0] and not policy.disabled


def _auto_trials(policy, tokens, steps):
    """What each of ``steps`` automatic-choice steps ran under: (full graphs flag, graph flag, layers left unchecked)."""
    seen = []

    def step():
        seen.append(
            (
                skip_recompute.full_graphs[0],
                skip_recompute.auto_graphs[0],
                {i for i, layer in enumerate(policy.layers) if not layer.gradient_checkpointing},
            )
        )
        return "loss"

    for _ in range(steps):
        policy._auto(step, tokens, lambda: None)
    return seen


@pytest.mark.parametrize(("value", "requested"), [(None, True), ("1", True), ("0", False)])
def test_the_graphed_trial_graphs_the_unchecked_layers_unless_full_graphs_are_turned_off(
    monkeypatch, value, requested
):
    _cuda(monkeypatch)
    monkeypatch.setattr(skip_recompute, "full_graphs", [False])
    monkeypatch.setattr(skip_recompute, "auto_graphs", [False])
    monkeypatch.setattr(skip_recompute, "release_layer_cuda_graphs", lambda layers: None)
    monkeypatch.delenv("HALO_FULL_LAYER_GRAPHS", raising=False)
    if value is not None:
        monkeypatch.setenv("HALO_FULL_LAYER_GRAPHS", value)
    policy = _policy({0: 1, 1: 1})
    policy.unchecked, policy.free, policy.measured_tokens = {1}, 10, 4096
    seen = _auto_trials(policy, 4096, 5)
    assert [full for full, _, _ in seen[:2]] == [False, False]  # two skip trials, eager
    assert [graphs for _, graphs, _ in seen[2:]] == [True, True, True]
    assert [full for full, _, _ in seen[2:]] == [requested] * 3
    assert [unchecked for _, _, unchecked in seen[2:]] == [{1} if requested else set()] * 3


def test_full_graphs_must_not_lose_to_the_skip_steps_but_plain_graphs_get_slack(monkeypatch):
    _cuda(monkeypatch)
    monkeypatch.setattr(skip_recompute, "full_graphs", [False])
    monkeypatch.setattr(skip_recompute, "auto_graphs", [False])
    monkeypatch.setattr(skip_recompute, "release_layer_cuda_graphs", lambda layers: None)
    for value, expected in (("1", "skip"), ("0", "graphs")):
        monkeypatch.setenv("HALO_FULL_LAYER_GRAPHS", value)
        policy = _policy({0: 1, 1: 1})
        policy.unchecked, policy.free, policy.measured_tokens = {1}, 10, 4096
        policy.plans[4096] = {"skip": [1.0, 1.0], "graphs": [1.05] * 3, "pick": None, "full": value == "1"}
        _auto_trials(policy, 4096, 1)
        assert policy.plans[4096]["pick"] == expected


def test_an_explicit_skip_run_leaves_full_graphs_off_unless_asked(monkeypatch):
    monkeypatch.delenv("HALO_FULL_LAYER_GRAPHS", raising=False)
    assert not skip_recompute.full_layer_graphs_requested()


def test_full_graphs_need_an_unchecked_layer(monkeypatch):
    _cuda(monkeypatch)
    monkeypatch.setattr(skip_recompute, "full_graphs", [False])
    monkeypatch.setattr(skip_recompute, "auto_graphs", [False])
    monkeypatch.setattr(skip_recompute, "release_layer_cuda_graphs", lambda layers: None)
    monkeypatch.setenv("HALO_FULL_LAYER_GRAPHS", "1")
    policy = _policy({0: 1})
    policy.unchecked, policy.free, policy.measured_tokens = set(), 10, 4096
    assert [full for full, _, _ in _auto_trials(policy, 4096, 5)] == [False] * 5


def test_a_change_between_plain_and_full_graphs_frees_the_pools(monkeypatch):
    _cuda(monkeypatch)
    monkeypatch.setattr(skip_recompute, "full_graphs", [False])
    monkeypatch.setattr(skip_recompute, "auto_graphs", [False])
    released = []
    monkeypatch.setattr(skip_recompute, "release_layer_cuda_graphs", lambda layers: released.append(1))
    policy = _policy({})
    policy._graphs(True)
    policy._graphs(True)
    assert not released
    policy._graphs(True, full=True)
    policy._graphs(True, full=True)
    assert len(released) == 1
    policy._graphs(False)
    assert len(released) == 2 and not skip_recompute.full_graphs[0] and not skip_recompute.auto_graphs[0]


def test_a_real_peak_unchecks_the_smallest_still_checked_layers_that_fit_the_room_it_leaves(monkeypatch):
    """The B300 case: 16 GiB slack, a 236 GiB measuring peak; the real step peaks 16 GiB lower than it plus its sets."""
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "16")
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_SLACK_GIB", "16")  # the re-plan's own default slack is tested below
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_FILL", "1")  # the whole room; the default share is tested below
    total = 268 * _GIB  # budget 252 GiB
    policy = _policy({0: 19 * _GIB, 1: 5 * _GIB, 2: 4 * _GIB, 3: 30 * _GIB})
    policy._decide(peak=236 * _GIB, total=total)
    assert policy.unchecked == {1, 2}  # 16 GiB of room: 4 + 5, not 19
    policy.refining = True
    policy._refine(peak=(236 - 16 + 9) * _GIB, total=total)  # 23 GiB of room now
    assert policy.unchecked == {0, 1, 2} and policy.refining  # 19 fits, 30 does not
    policy._refine(peak=(236 - 16 + 28) * _GIB, total=total)  # 4 GiB of room
    assert policy.unchecked == {0, 1, 2} and not policy.refining
    policy._refine(peak=260 * _GIB, total=total)  # over the budget: nothing is taken back or added
    assert policy.unchecked == {0, 1, 2}


@pytest.mark.parametrize(
    ("fill", "unchecked"), [(None, {0, 1, 2}), ("0.8", {1, 2}), ("0.9", {0, 1, 2}), ("2", {0, 1, 2})]
)
def test_a_re_plan_fills_only_its_share_of_the_room_a_real_step_leaves(monkeypatch, fill, unchecked):
    """23 GiB of room: 0.8 of it (18.4) leaves the 19 GiB layer checked, 0.9 (20.7) and the default 0.95 (21.85) take
    it; above 1 is clamped."""
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "16")
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_SLACK_GIB", "16")
    if fill is None:
        monkeypatch.delenv("HALO_SKIP_REAL_PEAK_FILL", raising=False)
    else:
        monkeypatch.setenv("HALO_SKIP_REAL_PEAK_FILL", fill)
    policy = _policy({0: 19 * _GIB, 1: 5 * _GIB, 2: 4 * _GIB, 3: 30 * _GIB})
    policy.unchecked, policy.refining = {1, 2}, True
    policy._refine(peak=(236 - 16 + 9) * _GIB, total=268 * _GIB)
    assert policy.unchecked == unchecked
    assert policy.refining == (unchecked != {1, 2})


def test_a_re_plan_with_a_fill_of_zero_adds_nothing(monkeypatch):
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "16")
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_FILL", "0")
    policy = _policy({0: 1, 1: 5 * _GIB})
    policy.unchecked, policy.refining = {1}, True
    policy._refine(peak=100 * _GIB, total=268 * _GIB)
    assert policy.unchecked == {1} and not policy.refining and policy.last_good is None


@pytest.mark.parametrize(
    ("slack", "fill", "unchecked"),
    [(None, None, {0, 1, 2}), ("16", None, {1, 2}), (None, "0.8", {1, 2}), ("0", None, {0, 1, 2})],
)
def test_a_re_plan_leaves_8_gib_free_and_fills_95_percent_by_default(monkeypatch, slack, fill, unchecked):
    """A real step peaking at 239 of 268 GiB leaves 21 GiB under the re-plan's default 8 GiB slack; 0.95 of it (19.95)
    takes the 19 GiB layer. The first plan's 16 GiB slack (13 GiB of room) or a 0.8 fill (16.8) would not."""
    monkeypatch.delenv("HALO_SKIP_SLACK_GIB", raising=False)
    for name, value in (("HALO_SKIP_REAL_PEAK_SLACK_GIB", slack), ("HALO_SKIP_REAL_PEAK_FILL", fill)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    policy = _policy({0: 19 * _GIB, 1: 5 * _GIB, 2: 4 * _GIB, 3: 30 * _GIB})
    policy.unchecked, policy.refining = {1, 2}, True
    policy._refine(peak=239 * _GIB, total=268 * _GIB)
    assert policy.unchecked == unchecked
    assert policy.last_good == ({1, 2} if unchecked != {1, 2} else None)


def test_the_first_plan_keeps_its_16_gib_slack_whatever_the_re_plan_slack(monkeypatch):
    monkeypatch.delenv("HALO_SKIP_SLACK_GIB", raising=False)
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_SLACK_GIB", "0")
    policy = _policy({0: 19 * _GIB, 1: 5 * _GIB, 2: 4 * _GIB, 3: 30 * _GIB})
    policy._decide(peak=236 * _GIB, total=268 * _GIB)
    assert policy.free == 16 * _GIB and policy.unchecked == {1, 2}  # 9 of 16 GiB taken; 19 does not fit


def test_the_re_plan_budget_is_never_below_the_first_plans(monkeypatch):
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "4")
    monkeypatch.delenv("HALO_SKIP_REAL_PEAK_SLACK_GIB", raising=False)
    assert skip_recompute.real_peak_budget(268 * _GIB) == skip_recompute.skip_budget(268 * _GIB) == 264 * _GIB
    monkeypatch.delenv("HALO_SKIP_SLACK_GIB", raising=False)
    assert skip_recompute.real_peak_budget(268 * _GIB) == 260 * _GIB


def _explicit_run(monkeypatch, real_peak, peaks):
    """An explicit skip run on a 268 GiB card with a 16 GiB slack; ``peaks`` are what each step's peak reads."""
    _cuda(monkeypatch)
    monkeypatch.setenv("HALO_SKIP_RECOMPUTE", "1")
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "16")
    monkeypatch.delenv("HALO_SKIP_REAL_PEAK_FILL", raising=False)
    monkeypatch.delenv("HALO_SKIP_REAL_PEAK_SLACK_GIB", raising=False)
    monkeypatch.delenv("HALO_FULL_LAYER_GRAPHS", raising=False)
    if real_peak is None:
        monkeypatch.delenv("HALO_SKIP_REAL_PEAK", raising=False)
    else:
        monkeypatch.setenv("HALO_SKIP_REAL_PEAK", real_peak)
    monkeypatch.setattr(skip_recompute, "release_layer_cuda_graphs", lambda layers: None)
    resets = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: resets.append(1))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: peaks.pop(0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: type("P", (), {"total_memory": 268 * _GIB}))
    policy = _policy({})
    policy._wrapped, policy.measured_tokens, policy.measuring = True, 0, False
    for layer in policy.layers:
        layer.gradient_checkpointing = True
    sizes = {0: 19 * _GIB, 1: 5 * _GIB, 2: 4 * _GIB, 3: 30 * _GIB}

    def step():
        if policy.measuring:
            policy.saved.update(sizes)
        return "loss"

    return policy, step, resets


@pytest.mark.parametrize("real_peak", [None, "0", "1"])
def test_only_the_switch_resizes_the_plan_and_only_from_a_step_of_the_measured_size(monkeypatch, real_peak):
    peaks = [236 * _GIB, 225 * _GIB, 248 * _GIB]  # 35 GiB of room, then 12: 0.95 of each takes 19, then not 30
    policy, step, resets = _explicit_run(monkeypatch, real_peak, peaks)
    assert policy.run(step, 4096, lambda: None) == "loss"  # measuring step
    assert policy.unchecked == {1, 2}
    assert policy.run(step, 2048, lambda: None) == "loss"  # smaller: its peak says nothing of the largest step
    assert policy.unchecked == {1, 2} and len(resets) == 1
    policy.run(step, 4096, lambda: None)
    on = real_peak != "0"  # on by default
    assert policy.unchecked == ({0, 1, 2} if on else {1, 2})
    policy.run(step, 4096, lambda: None)  # 4 GiB of room: nothing more, and no more re-planning
    policy.run(step, 4096, lambda: None)
    assert len(resets) == (3 if on else 1)
    assert [layer.gradient_checkpointing for layer in policy.layers] == [not on, False, False, True]


def _checked_in_each_call(policy, step):
    """``step`` wrapped to record which layers each call ran checkpointed."""
    seen = []

    def recording():
        seen.append([layer.gradient_checkpointing for layer in policy.layers])
        return step()

    return recording, seen


def test_a_resized_plan_that_runs_out_of_memory_is_redone_fully_checkpointed_and_rolled_back(monkeypatch, caplog):
    peaks = [236 * _GIB, 225 * _GIB]
    policy, step, resets = _explicit_run(monkeypatch, "1", peaks)
    policy.run(step, 4096, lambda: None)
    policy.run(step, 4096, lambda: None)
    assert policy.unchecked == {0, 1, 2} and policy.last_good == {1, 2}
    failing, calls = _step_that_runs_out_of_memory(1)
    failing, seen = _checked_in_each_call(policy, failing)
    cleared = []
    with caplog.at_level("WARNING", logger=skip_recompute.__name__):
        assert policy.run(failing, 4096, lambda: cleared.append(1)) == "loss"
    assert len(calls) == 2 and cleared and not policy.disabled
    assert seen == [[False, False, False, True], [True, True, True, True]]  # the redo is fully checkpointed
    assert "rolling back" in caplog.text
    assert policy.unchecked == {1, 2} and not policy.refining
    # Later steps keep skipping under the plan that worked, with no more re-planning.
    later, seen = _checked_in_each_call(policy, step)
    before = len(resets)
    for _ in range(3):
        assert policy.run(later, 4096, lambda: None) == "loss"
    assert seen == [[True, False, False, True]] * 3 and len(resets) == before and not policy.disabled


def test_a_plan_that_ran_and_then_runs_out_of_memory_still_turns_the_policy_off(monkeypatch):
    """With nothing to roll back to (no re-plan, or already rolled back), the step is redone and the policy is off."""
    peaks = [236 * _GIB, 225 * _GIB]
    policy, step, _ = _explicit_run(monkeypatch, "1", peaks)
    policy.run(step, 4096, lambda: None)
    policy.run(step, 4096, lambda: None)
    policy.run(_step_that_runs_out_of_memory(1)[0], 4096, lambda: None)  # rolled back to {1, 2}
    assert policy.unchecked == {1, 2} and not policy.disabled
    failing, calls = _step_that_runs_out_of_memory(1)
    assert policy.run(failing, 4096, lambda: None) == "loss"
    assert len(calls) == 2 and policy.disabled
    assert all(layer.gradient_checkpointing for layer in policy.layers)


def test_a_new_measurement_forgets_the_plan_to_roll_back_to(monkeypatch):
    peaks = [236 * _GIB, 225 * _GIB, 236 * _GIB]
    policy, step, _ = _explicit_run(monkeypatch, "1", peaks)
    policy.run(step, 4096, lambda: None)
    policy.run(step, 4096, lambda: None)
    assert policy.last_good == {1, 2}
    policy.run(step, 8192, lambda: None)  # larger: measured afresh
    assert policy.last_good is None and policy.unchecked == {1, 2}


# Per pass (HALO_SKIP_RECOMPUTE_PER_PASS): layers 0 and 1 run once; 2 and 3 are looped, 3 passes each, 6 GiB a pass.
_PER_PASS_SAVED = {0: 4 * _GIB, 1: 5 * _GIB, 2: 18 * _GIB, 3: 18 * _GIB}
_PER_PASS_CALLS = {(index, call): 6 * _GIB for index in (2, 3) for call in range(3)}


def _per_pass_policy(monkeypatch, on=True):
    monkeypatch.setenv("HALO_SKIP_SLACK_GIB", "16")
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_SLACK_GIB", "8")
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_FILL", "1")
    if on:
        monkeypatch.setenv("HALO_SKIP_RECOMPUTE_PER_PASS", "1")
    else:
        monkeypatch.delenv("HALO_SKIP_RECOMPUTE_PER_PASS", raising=False)
    policy = _policy(dict(_PER_PASS_SAVED))
    policy.saved_calls = dict(_PER_PASS_CALLS)
    policy.passes = {0: 1, 1: 1, 2: 3, 3: 3}
    return policy


@pytest.mark.parametrize("on", [False, True])
def test_per_pass_takes_the_passes_of_a_looped_layer_too_big_to_take_whole(monkeypatch, on):
    """15 GiB of room: the two plain layers (9), then no 18 GiB looped layer; per pass, one 6 GiB pass of one."""
    policy = _per_pass_policy(monkeypatch, on)
    policy._decide(peak=(268 - 16 - 15) * _GIB, total=268 * _GIB)
    assert policy.unchecked == {0, 1}
    assert policy.unchecked_calls == ({(2, 0)} if on else set())


def test_per_pass_re_plan_adds_passes_and_unchecks_a_layer_whole_once_all_its_passes_are(monkeypatch):
    policy = _per_pass_policy(monkeypatch)
    policy.unchecked, policy.refining = {0, 1}, True
    policy._refine(peak=(268 - 8 - 13) * _GIB, total=268 * _GIB)  # 13 GiB: two passes, not the whole 18 GiB layer
    assert policy.unchecked == {0, 1} and policy.unchecked_calls == {(2, 0), (2, 1)} and policy.refining
    assert policy.last_good == {0, 1} and policy.last_good_calls == set()
    policy._refine(peak=(268 - 8 - 7) * _GIB, total=268 * _GIB)  # 7 GiB: the layer's last pass
    assert policy.unchecked == {0, 1, 2} and policy.unchecked_calls == set() and policy.refining
    assert policy.last_good == {0, 1} and policy.last_good_calls == {(2, 0), (2, 1)}
    policy._refine(peak=(268 - 8 - 5) * _GIB, total=268 * _GIB)  # 5 GiB: no pass fits
    assert policy.unchecked == {0, 1, 2} and not policy.refining


def test_per_pass_needs_every_pass_measured_else_plans_the_layer_whole(monkeypatch):
    policy = _per_pass_policy(monkeypatch)
    del policy.saved_calls[(2, 2)]
    policy._decide(peak=(268 - 16 - 15) * _GIB, total=268 * _GIB)
    assert policy.unchecked == {0, 1} and policy.unchecked_calls == {(3, 0)}


def _looped_layers(policy):
    """Each layer's checkpoint function records that it ran; ``forward`` calls every layer ``passes`` times, as the
    looped model does, each call followed by the layer's forward hooks."""
    ran = []

    def checkpoint(function, *args, **kwargs):
        ran.append(1)
        return function(*args, **kwargs)

    for index, layer in enumerate(policy.layers):
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = checkpoint
    policy._wrapped, policy.measuring, policy._hooked = False, False, set()
    policy._passes_by_id = {id(layer): policy.passes[index] for index, layer in enumerate(policy.layers)}
    policy._wrap()

    def call(index, layer):
        state = "unchecked"
        if layer.gradient_checkpointing:
            ran.clear()
            layer._gradient_checkpointing_func(lambda: None)
            state = "checked" if ran else "lost"
        for hook in layer._forward_hooks.values():
            hook(layer, (), None)
        return state

    def forward():
        return [
            (index, call(index, layer))
            for index, layer in enumerate(policy.layers)
            for _ in range(policy.passes[index])
        ]

    return forward, call


def test_a_pass_left_unchecked_runs_outside_the_checkpoint_and_the_count_restarts_each_step(monkeypatch):
    policy = _per_pass_policy(monkeypatch)
    forward, call = _looped_layers(policy)
    assert policy._hooked == {2, 3}
    policy._set({0}, {(2, 1), (3, 0), (3, 2)})
    expected = [
        (0, "unchecked"),
        (1, "checked"),
        (2, "checked"),
        (2, "unchecked"),
        (2, "checked"),
        (3, "unchecked"),
        (3, "checked"),
        (3, "unchecked"),
    ]
    assert forward() == expected
    assert forward() == expected  # a second micro-batch: the passes count on modulo the loop
    call(3, policy.layers[3])  # a step that ran out of memory part-way
    policy._set({0}, {(2, 1), (3, 0), (3, 2)})
    assert forward() == expected
    policy._set(set())  # a fully checkpointed step (measuring, redo, graphs) bypasses nothing
    assert all(state == "checked" for _, state in forward())


def test_a_per_pass_re_plan_that_runs_out_of_memory_rolls_back_its_passes(monkeypatch, caplog):
    """The re-plan added passes only, no whole layer: the roll-back still finds a plan to return to."""
    policy, step, _ = _explicit_run(monkeypatch, "1", [236 * _GIB, (268 - 8 - 7) * _GIB])
    monkeypatch.setenv("HALO_SKIP_RECOMPUTE_PER_PASS", "1")
    monkeypatch.setenv("HALO_SKIP_REAL_PEAK_FILL", "1")
    policy.passes, policy._hooked = {0: 1, 1: 1, 2: 3, 3: 3}, {2, 3}
    sizes = {0: 4 * _GIB, 1: 5 * _GIB, 2: 18 * _GIB, 3: 18 * _GIB}

    def measured():
        if policy.measuring:
            policy.saved.update(sizes)
            policy.saved_calls.update(_PER_PASS_CALLS)
        return "loss"

    policy.run(measured, 4096, lambda: None)  # 16 GiB of room: the plain layers and one pass
    assert policy.unchecked == {0, 1} and policy.unchecked_calls == {(2, 0)}
    policy.run(measured, 4096, lambda: None)  # 7 GiB more: one more pass, no more whole layers
    assert policy.unchecked == {0, 1} and policy.unchecked_calls == {(2, 0), (2, 1)}
    assert policy.last_good == {0, 1} and policy.last_good_calls == {(2, 0)}
    failing, calls = _step_that_runs_out_of_memory(1)
    lives = []

    def recording():
        lives.append(set(policy._live_calls))
        return failing()

    with caplog.at_level("WARNING", logger=skip_recompute.__name__):
        assert policy.run(recording, 4096, lambda: None) == "loss"
    assert len(calls) == 2 and not policy.disabled and "rolling back" in caplog.text
    assert lives == [{(2, 0), (2, 1)}, set()]  # the redo is fully checkpointed
    assert policy.unchecked == {0, 1} and policy.unchecked_calls == {(2, 0)} and not policy.refining


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
