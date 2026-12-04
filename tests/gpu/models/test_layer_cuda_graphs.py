#!/usr/bin/env python
"""Layer CUDA graphs on CUDA: a layer called three times per forward, as Inkling-2-Mini's looped layers are, gives the
eager outputs and input and parameter gradients through its graphs under a reentrant checkpoint; without one, where a
backward graph would read the activations of the latest forward replay, it runs eagerly with the same result."""

import torch
import torch.nn as nn
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.layer_cuda_graphs import install_layer_cuda_graphs
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
PASSES = 3
STEPS = 3
TOLERANCE = 1e-5


class _Layer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(32, 64)
        self.down = nn.Linear(64, 32)
        self.norm = nn.LayerNorm(32)

    def forward(self, hidden, bias, scale=1.0):
        return self.norm(hidden + self.down(torch.relu(self.up(hidden + bias))) * scale)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(), _Layer()])

    def forward(self, hidden, bias):
        for _ in range(PASSES):
            for layer in self.layers:
                hidden = layer(hidden, bias, scale=0.5)
        return hidden


def _run(model: _Model, checkpointed: bool) -> list[tuple]:
    for layer in model.layers:
        layer.gradient_checkpointing = checkpointed
        layer._gradient_checkpointing_func = lambda fn, *a: torch.utils.checkpoint.checkpoint(
            fn, *a, use_reentrant=True
        )
    results = []
    for step in range(STEPS):
        generator = torch.Generator(DEV).manual_seed(step)
        hidden = torch.randn(2, 16, 32, device=DEV, generator=generator, requires_grad=True)
        bias = torch.randn(2, 16, 32, device=DEV, generator=generator, requires_grad=True)
        model.zero_grad()
        out = model(hidden, bias)
        (out * torch.linspace(-1, 1, 32, device=DEV)).sum().backward()
        results.append(
            (out.detach(), hidden.grad.clone(), bias.grad.clone(), [p.grad.clone() for p in model.parameters()])
        )
    return results


def _assert_same(actual: list[tuple], expected: list[tuple]) -> None:
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got[0], want[0], rtol=TOLERANCE, atol=TOLERANCE)
        torch.testing.assert_close(got[1], want[1], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(got[2], want[2], rtol=1e-4, atol=1e-5)
        for g, w in zip(got[3], want[3], strict=True):
            torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-5)


def check_looped_layers_match_eager(checkpointed: bool) -> None:
    torch.manual_seed(0)
    eager = _Model().to(DEV)
    graphed = _Model().to(DEV)
    graphed.load_state_dict(eager.state_dict())
    expected = _run(eager, checkpointed)
    install_layer_cuda_graphs(graphed)
    _assert_same(_run(graphed, checkpointed), expected)
    captured = [g for layer in graphed.layers for g in layer._cuda_graphs.graphed.values()]
    if checkpointed:
        assert captured and all(g is not None for g in captured), "a signature fell back to eager"
    else:
        assert not captured, "a grad-enabled forward outside a recompute was captured"


@gpu_test_main(exact_world_size=1, prefix="layer_cuda_graphs", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "looped_layers_checkpointed", lambda: check_looped_layers_match_eager(True))
    record_check(checks, "unchecked_layers_run_eagerly", lambda: check_looped_layers_match_eager(False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
