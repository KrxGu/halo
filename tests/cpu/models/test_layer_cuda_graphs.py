"""Layer CUDA graphs on a CPU box: a call signature keys on structure, shapes, dtypes and grad flags and refuses an
unhashable leaf, the gradient clone returns a fresh buffer, and a layer with no CUDA tensor runs its own forward with
the same output and gradients."""

import pytest
import torch
import torch.nn as nn
from torch.utils._pytree import tree_flatten
from transformers.modeling_layers import GradientCheckpointingLayer

import halo.models.layer_cuda_graphs as layer_cuda_graphs
from halo.models.layer_cuda_graphs import _CloneGradient, _Signature, install_layer_cuda_graphs

pytestmark = pytest.mark.cpu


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
