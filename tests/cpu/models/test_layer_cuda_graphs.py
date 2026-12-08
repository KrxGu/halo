"""Layer CUDA graphs on a CPU box: a call signature keys on structure, shapes, dtypes and grad flags and refuses an
unhashable leaf, the gradient clone returns a fresh buffer, and a layer with no CUDA tensor runs its own forward with
the same output and gradients."""

import functools

import pytest
import torch
import torch.nn as nn
from torch.utils._pytree import tree_flatten
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.layer_cuda_graphs as layer_cuda_graphs
from halo.models.layer_cuda_graphs import _CloneGradient, _Signature, install_layer_cuda_graphs


class _Layer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, hidden, scale=1.0, extra=None):
        out = self.proj(hidden) * scale
        return out if extra is None else out + extra


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = _Layer()


def _signature(*args, **kwargs):
    leaves, spec = tree_flatten((args, kwargs))
    return _Signature(leaves, spec)


def test_signature_keys_on_shape_dtype_grad_flag_and_constants():
    base = _signature(torch.zeros(2, 4, requires_grad=True), scale=2.0)
    assert base.key == _signature(torch.ones(2, 4, requires_grad=True), scale=2.0).key
    assert base.key != _signature(torch.zeros(3, 4, requires_grad=True), scale=2.0).key
    assert base.key != _signature(torch.zeros(2, 4, dtype=torch.bfloat16, requires_grad=True), scale=2.0).key
    assert base.key != _signature(torch.zeros(2, 4), scale=2.0).key
    assert base.key != _signature(torch.zeros(2, 4, requires_grad=True), scale=3.0).key
    assert base.key != _signature(torch.zeros(2, 4, requires_grad=True), scale=2.0, extra=torch.zeros(2, 4)).key


def test_signature_refuses_a_leaf_it_cannot_key():
    assert _signature(torch.zeros(2), scale=1.0).is_keyable
    assert not _signature(torch.zeros(2), scale=object()).is_keyable


def test_clone_gradient_hands_back_a_fresh_buffer():
    source = torch.zeros(3, requires_grad=True)
    out = _CloneGradient.apply(source)
    grad = torch.ones(3)
    out.backward(grad)
    assert source.grad is not grad
    assert source.grad.data_ptr() != grad.data_ptr()
    assert torch.equal(source.grad, grad)


def test_install_refuses_a_model_without_a_layer():
    with pytest.raises(RuntimeError, match="no GradientCheckpointingLayer"):
        install_layer_cuda_graphs(nn.Linear(2, 2))


def test_install_refuses_a_multi_process_run(monkeypatch):
    monkeypatch.setattr(layer_cuda_graphs, "get_global_world_size", lambda: 2)
    with pytest.raises(RuntimeError, match="world size 2"):
        install_layer_cuda_graphs(_Model())


def test_a_layer_with_no_cuda_tensor_runs_its_own_forward():
    torch.manual_seed(0)
    model = _Model()
    hidden = torch.randn(2, 4, requires_grad=True)
    expected = model.layer(hidden, scale=2.0)
    expected.sum().backward()
    expected_grad, hidden.grad = hidden.grad.clone(), None
    assert install_layer_cuda_graphs(model) == 1
    actual = model.layer(hidden, scale=2.0)
    actual.sum().backward()
    assert torch.equal(actual, expected)
    assert torch.equal(hidden.grad, expected_grad)
    assert model.layer._cuda_graphs.graphed == {}


class _FakeCapture:
    """Stands in for ``make_graphed_callables`` on a CPU box: the 'graphed' callable runs the layer eagerly, and
    ``captures`` counts the captures asked for."""

    def __init__(self):
        self.captures = 0

    def __call__(self, call, samples, **kwargs):
        self.captures += 1
        return lambda *tensors: call(*tensors)


@pytest.fixture
def full_graphs_on(monkeypatch):
    capture = _FakeCapture()
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", capture)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(layer_cuda_graphs._Signature, "has_cuda_tensor", property(lambda self: True))
    monkeypatch.setattr(layer_cuda_graphs, "full_graphs", [True])
    monkeypatch.setattr(layer_cuda_graphs, "_backward_epoch", [0])
    return capture


def _loop_step(model, hidden, passes):
    out = hidden
    for _ in range(passes):
        out = model.layer(out, scale=1.0)
    out.sum().backward()
    return out.detach().clone(), [p.grad.clone() for p in model.parameters()]


def _eager_reference(passes):
    torch.manual_seed(0)
    model = _Model()
    hidden = torch.randn(2, 4, requires_grad=True)
    return model, hidden, _loop_step(model, hidden, passes)


def test_a_looped_layer_gets_one_graph_per_call_and_reuses_them_each_step(full_graphs_on):
    model, hidden, (expected_out, expected_grads) = _eager_reference(3)
    for p in model.parameters():
        p.grad = None
    install_layer_cuda_graphs(model)
    for step in range(4):
        for p in model.parameters():
            p.grad = None
        out, grads = _loop_step(model, hidden.detach().clone().requires_grad_(), 3)
        assert torch.equal(out, expected_out)
        for grad, expected in zip(grads, expected_grads, strict=True):
            assert torch.equal(grad, expected)
        # Step 0 runs every call eagerly, step 1 captures one graph per call, later steps capture nothing more.
        assert full_graphs_on.captures == (0 if step == 0 else 3)
    assert sorted(key[0] for key in model.layer._cuda_graphs.graphed) == [1, 2, 3]
    assert layer_cuda_graphs.count_layer_graphs([model.layer]) == (3, 0)


def test_a_checkpointed_layer_takes_no_per_call_graph(full_graphs_on):
    model = _Model()
    model.layer.gradient_checkpointing = True
    model.layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
    install_layer_cuda_graphs(model)
    for _ in range(3):
        model.layer(torch.randn(2, 4, requires_grad=True)).sum().backward()
    assert full_graphs_on.captures == 0
    assert model.layer._cuda_graphs.graphed == {}


def test_full_graphs_off_leaves_an_unchecked_layer_eager(full_graphs_on, monkeypatch):
    monkeypatch.setattr(layer_cuda_graphs, "full_graphs", [False])
    model = _Model()
    install_layer_cuda_graphs(model)
    for _ in range(3):
        model.layer(torch.randn(2, 4, requires_grad=True)).sum().backward()
    assert full_graphs_on.captures == 0


def test_a_replay_before_the_earlier_backward_refuses_to_run_it(full_graphs_on):
    model = _Model()
    install_layer_cuda_graphs(model)
    for _ in range(2):  # the first step runs eagerly, the second captures
        model.layer(torch.randn(2, 4, requires_grad=True)).sum().backward()
    hidden = torch.randn(2, 4, requires_grad=True)
    graphs = model.layer._cuda_graphs
    call = next(iter(graphs.graphed.values()))
    first = graphs._replay_full(call, _signature(hidden, scale=1.0))
    graphs._replay_full(call, _signature(hidden, scale=1.0))
    with pytest.raises(RuntimeError, match="replayed again before the backward"):
        first.sum().backward()


def test_a_layer_called_more_than_the_cap_runs_the_rest_eagerly(full_graphs_on):
    model = _Model()
    install_layer_cuda_graphs(model)
    calls = layer_cuda_graphs.MAX_FULL_CALLS_PER_LAYER + 3
    for _ in range(2):
        out = torch.randn(2, 4, requires_grad=True)
        for _ in range(calls):
            out = model.layer(out)
        out.sum().backward()
    assert len(model.layer._cuda_graphs.graphed) == layer_cuda_graphs.MAX_FULL_CALLS_PER_LAYER


def test_a_failed_capture_runs_that_call_eagerly_and_is_not_retried(full_graphs_on, monkeypatch):
    attempts = []

    def failing(call, samples, **kwargs):
        attempts.append(1)
        raise RuntimeError("capture failed")

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", failing)
    model = _Model()
    install_layer_cuda_graphs(model)
    for _ in range(4):
        model.layer(torch.randn(2, 4, requires_grad=True)).sum().backward()
    assert len(attempts) == 1
    assert layer_cuda_graphs.count_layer_graphs([model.layer]) == (0, 1)


def test_one_failed_capture_stops_the_layers_other_calls_from_trying(full_graphs_on, monkeypatch):
    attempts = []

    def failing(call, samples, **kwargs):
        attempts.append(1)
        raise RuntimeError("capture failed")

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", failing)
    model = _Model()
    install_layer_cuda_graphs(model)
    for _ in range(3):
        _loop_step(model, torch.randn(2, 4, requires_grad=True), 3)
    assert len(attempts) == 1
    assert layer_cuda_graphs.count_layer_graphs([model.layer]) == (0, 3)


class _StaticBufferCapture:
    """Stands in for ``make_graphed_callables`` as it hands back gradients: its backward writes the gradients of the
    inputs and of the module's parameters into buffers owned by the 'graph' and returns detached views of them, as the
    real one returns its static buffers, so a later replay overwrites whatever still aliases them."""

    def __call__(self, call, samples, **kwargs):
        params = tuple(p for p in call.parameters() if p.requires_grad)
        static: list = []

        class _Graphed(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *inputs):
                ctx.inputs = [t.detach() for t in inputs[: len(samples)]]
                return call(*ctx.inputs).detach()

            @staticmethod
            def backward(ctx, grad):
                with torch.enable_grad():
                    inputs = [t.requires_grad_(s.requires_grad) for t, s in zip(ctx.inputs, samples, strict=True)]
                    targets = [t for t in inputs if t.requires_grad] + list(params)
                    grads = torch.autograd.grad(call(*inputs), targets, grad, allow_unused=True)
                if not static:
                    static.extend(None if g is None else torch.empty_like(g) for g in grads)
                for buffer, g in zip(static, grads, strict=True):
                    if buffer is not None:
                        buffer.copy_(g)
                out = iter(b if b is None else b.detach() for b in static)
                return (*(next(out) if s.requires_grad else None for s in samples), *out)

        return lambda *tensors: _Graphed.apply(*tensors, *params)


def _static_buffer_graphs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", _StaticBufferCapture())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(layer_cuda_graphs._Signature, "has_cuda_tensor", property(lambda self: True))
    monkeypatch.setattr(layer_cuda_graphs, "_backward_epoch", [0])


def _accumulating_steps(model, accumulate, passes=3, checkpointed=True, steps=3):
    """``steps`` optimizer steps of ``accumulate`` micro-batches through ``passes`` calls of the layer; per step the last
    output, the last input's gradient and the parameter gradients."""
    if checkpointed:
        model.layer.gradient_checkpointing = True
        model.layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)
    results = []
    for step in range(steps):
        model.zero_grad()
        for micro in range(accumulate):
            generator = torch.Generator().manual_seed(step * 10 + micro)
            hidden = torch.randn(2, 4, generator=generator, requires_grad=True)
            out = hidden
            for _ in range(passes):
                out = model.layer(out, scale=0.5)
            (out * torch.linspace(-1, 1, 4)).sum().backward()
        results.append((out.detach().clone(), hidden.grad.clone(), [p.grad.clone() for p in model.parameters()]))
    return results


def _assert_same_steps(actual, expected):
    for (out, hidden_grad, grads), (want_out, want_hidden_grad, want_grads) in zip(actual, expected, strict=True):
        assert torch.equal(out, want_out)
        assert torch.equal(hidden_grad, want_hidden_grad)
        for grad, want in zip(grads, want_grads, strict=True):
            torch.testing.assert_close(grad, want, rtol=1e-6, atol=1e-6)


def _twin_models():
    torch.manual_seed(0)
    eager, graphed = _Model(), _Model()
    graphed.load_state_dict(eager.state_dict())
    return eager, graphed


def _hooked(model) -> list[bool]:
    return [bool(p._backward_hooks) for p in model.parameters()]


@pytest.mark.parametrize("accumulate", [1, 2])
def test_checkpointed_graph_replays_sum_parameter_gradients(monkeypatch, accumulate):
    """One signature's backward replaying more than once before the optimizer (a looped layer's passes, micro-batches)
    sums its parameter gradients instead of letting a replay overwrite the gradient adopted from the static buffer."""
    monkeypatch.setenv("HALO_LAYER_CUDA_GRAPHS", "1")
    _static_buffer_graphs(monkeypatch)
    eager, graphed = _twin_models()
    expected = _accumulating_steps(eager, accumulate)
    install_layer_cuda_graphs(graphed)
    actual = _accumulating_steps(graphed, accumulate)
    assert layer_cuda_graphs.count_layer_graphs([graphed.layer]) == (1, 0)
    assert _hooked(graphed) == [True, True]
    _assert_same_steps(actual, expected)


@pytest.mark.parametrize("passes", [1, 3])
@pytest.mark.parametrize("accumulate", [1, 2])
def test_full_graph_path_sums_parameter_gradients_without_hooks(monkeypatch, accumulate, passes):
    """Per-call graphs hand back static buffers too, and a later micro-batch replays the same call's graph (with one pass
    the step's only graph, whose buffer the first micro-batch's ``.grad`` adopted). The path stays exact with no
    per-parameter hook: the layer's first call of a forward pass copies a ``.grad`` still present."""
    _static_buffer_graphs(monkeypatch)
    monkeypatch.setattr(layer_cuda_graphs, "full_graphs", [True])
    eager, graphed = _twin_models()
    expected = _accumulating_steps(eager, accumulate, passes, checkpointed=False)
    install_layer_cuda_graphs(graphed)
    actual = _accumulating_steps(graphed, accumulate, passes, checkpointed=False)
    assert layer_cuda_graphs.count_layer_graphs([graphed.layer]) == (passes, 0)
    assert graphed.layer._cuda_graphs.grad_hooks == []
    assert _hooked(graphed) == [False, False]
    _assert_same_steps(actual, expected)


def test_full_graph_path_drops_the_checkpointed_paths_hooks(monkeypatch):
    """A layer graphed on the checkpointed path and later left unchecked (a re-plan) loses its hooks at its next
    full-graph forward, and its gradients stay exact."""
    monkeypatch.setenv("HALO_LAYER_CUDA_GRAPHS", "1")
    _static_buffer_graphs(monkeypatch)
    eager, graphed = _twin_models()
    install_layer_cuda_graphs(graphed)
    _accumulating_steps(eager, 2)
    _accumulating_steps(graphed, 2)
    assert _hooked(graphed) == [True, True]
    monkeypatch.setattr(layer_cuda_graphs, "full_graphs", [True])
    for model in (eager, graphed):
        model.layer.gradient_checkpointing = False
    expected = _accumulating_steps(eager, 2, checkpointed=False)
    actual = _accumulating_steps(graphed, 2, checkpointed=False)
    assert graphed.layer._cuda_graphs.grad_hooks == []
    assert _hooked(graphed) == [False, False]
    _assert_same_steps(actual, expected)


def test_release_drops_the_hooks(monkeypatch):
    monkeypatch.setenv("HALO_LAYER_CUDA_GRAPHS", "1")
    _static_buffer_graphs(monkeypatch)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    _, graphed = _twin_models()
    install_layer_cuda_graphs(graphed)
    _accumulating_steps(graphed, 1)
    assert _hooked(graphed) == [True, True]
    layer_cuda_graphs.release_layer_cuda_graphs([graphed.layer])
    assert _hooked(graphed) == [False, False]


@pytest.mark.parametrize("full", [False, True])
def test_grad_copy_switch_off_installs_no_hook_and_copies_nothing(monkeypatch, full):
    """``HALO_GRAPH_GRAD_COPY=0`` (an A/B timing switch) removes both mechanisms: no hook, and on the full-graph path the
    adopted static buffer is overwritten again, which is the bug the default guards against."""
    monkeypatch.setenv("HALO_GRAPH_GRAD_COPY", "0")
    monkeypatch.setenv("HALO_LAYER_CUDA_GRAPHS", "1")
    _static_buffer_graphs(monkeypatch)
    monkeypatch.setattr(layer_cuda_graphs, "full_graphs", [full])
    eager, graphed = _twin_models()
    passes = 1 if full else 3
    expected = _accumulating_steps(eager, 2, passes, checkpointed=not full)
    install_layer_cuda_graphs(graphed)
    actual = _accumulating_steps(graphed, 2, passes, checkpointed=not full)
    assert _hooked(graphed) == [False, False]
    assert not torch.equal(actual[-1][2][0], expected[-1][2][0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
