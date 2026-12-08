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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
