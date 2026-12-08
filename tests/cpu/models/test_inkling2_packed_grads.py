"""Bit-equality of the copy-sparing switches, on against off: ``HALO_SWIGLU_PACKED_GRAD`` (the EP layer's packed
SwiGLU combine writes one ``gate_up`` gradient instead of two halves autograd concatenates) and
``HALO_RESID_READ_NO_UNBIND`` (a one-query residual read is squeezed, not unbound, so its backward stacks no copy)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.models.families import inkling2 as family
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.repo import probe_findings

_MARKER = "PACKED_GRAD_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_INKLING2_FUSED"] = "1"
from tests.cpu.models.test_inkling2_packed_grads import {{check}}
print({_MARKER!r} + "|".join({{check}}({{args}})))
"""


def _bool_masks() -> None:
    """This Triton interpreter refuses a mask held as a non-bool array (a row bound folded with a column bound);
    the compiled kernels take it, so the interpreter's masked loads and stores see it cast to bool."""
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle  # noqa: PLC0415 - interpreter only

    load, store = InterpreterBuilder.create_masked_load, InterpreterBuilder.create_masked_store

    def _bool(mask):
        return TensorHandle(mask.data.astype(bool), mask.dtype.scalar)

    InterpreterBuilder.create_masked_load = lambda self, ptrs, mask, *rest: load(self, ptrs, _bool(mask), *rest)
    InterpreterBuilder.create_masked_store = lambda self, ptrs, value, mask, *rest: store(
        self, ptrs, value, _bool(mask), *rest
    )


class _Layer(EPExpertComputeMixin):
    """The compute mixin alone, latched on a combine as an EP layer latches it."""

    def __init__(self, combine) -> None:
        self._fused_glu_mul = combine


def _run(flag: str, value: str, call, inputs: list[torch.Tensor]):
    os.environ[flag] = value
    try:
        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        out = call(*leaves)
        out = torch.stack(out) if isinstance(out, tuple) else out
        (out.float() * torch.linspace(-1, 1, out.numel()).reshape(out.shape)).sum().backward()
        return out.detach(), [t.grad for t in leaves], out.grad_fn
    finally:
        os.environ.pop(flag, None)


def swiglu_packed_findings(dtype_name: str) -> list[str]:
    """In the interpreter: the EP layer's packed combine over Inkling 2's SwiGLU, switch on against off: output and
    ``gate_up`` gradient ``torch.equal``, and the on path's gradient made without a split node."""
    family.apply_inkling2_patches()
    _bool_masks()
    dtype, found = getattr(torch, dtype_name), []
    generator = torch.Generator().manual_seed(0)
    for caps in ((4.0, 25.0), (1.5, 3.0)):
        swiglu = loop_modeling.Inkling2LoopSoftcappedSwiGLU(
            SimpleNamespace(mlp_gate_softcap=caps[0], mlp_up_softcap=caps[1])
        )
        layer = _Layer(swiglu.forward)
        for shape in ((7, 2 * 1152), (3, 5, 2 * 130), (0, 128), (33, 2 * 64)):
            gate_up = (torch.randn(*shape, generator=generator) * 8).to(dtype)

            def combine(x):
                return layer._glu_combine_packed(x)

            want, want_grads, want_fn = _run("HALO_SWIGLU_PACKED_GRAD", "0", combine, [gate_up])
            got, got_grads, got_fn = _run("HALO_SWIGLU_PACKED_GRAD", "1", combine, [gate_up])
            if not (torch.equal(got, want) and torch.equal(got_grads[0], want_grads[0])):
                found.append(f"{dtype_name} {caps} {shape}: outputs or gradients differ")
            if got.dtype != dtype or got_grads[0].dtype != dtype:
                found.append(f"{dtype_name} {caps} {shape}: dtypes {got.dtype} {got_grads[0].dtype}")
            if shape[0] and "Packed" not in type(got_fn).__name__:
                found.append(f"{dtype_name} {caps} {shape}: on path ran {type(got_fn).__name__}")
            if "Packed" in type(want_fn).__name__:
                found.append(f"{dtype_name} {caps} {shape}: off path ran the packed kernel")
    return found


def residual_read_findings(dtype_name: str) -> list[str]:
    """In the interpreter: the block read at one and at three queries, switch on against off: outputs and the
    gradients of the states and queries ``torch.equal``, and no unbind node on the one-query output with it on."""
    family.apply_inkling2_patches()
    _bool_masks()
    dtype, found = getattr(torch, dtype_name), []
    torch.manual_seed(0)
    config = tiny_inkling2_loop_config().text_config
    hidden = config.hidden_size
    for queries in (1, 3):
        read = loop_modeling.Inkling2LoopBlockAttentionResidual(config, queries)
        read.query.data.normal_(0.0, 0.5)
        for blocks in (1, 4):
            inputs = [torch.randn(2, 3, blocks, hidden).to(dtype), torch.randn(2, 3, hidden).to(dtype)]
            runs = {}
            for value in ("0", "1"):
                read.query.grad = None
                os.environ["HALO_RESID_READ_NO_UNBIND"] = value
                try:
                    leaves = [t.detach().clone().requires_grad_() for t in inputs]
                    outs = family._block_attention_residual_forward(read, *leaves)
                    out = torch.stack(outs)
                    (out.float() * torch.linspace(-1, 1, out.numel()).reshape(out.shape)).sum().backward()
                    runs[value] = (out.detach(), [t.grad for t in leaves], read.query.grad.clone(), outs[0].grad_fn)
                finally:
                    os.environ.pop("HALO_RESID_READ_NO_UNBIND", None)
            (want, want_grads, want_query, _), (got, got_grads, got_query, got_fn) = runs["0"], runs["1"]
            label = f"{dtype_name} queries={queries} blocks={blocks}"
            if not (
                torch.equal(got, want)
                and all(torch.equal(a, b) for a, b in zip(got_grads, want_grads, strict=True))
                and torch.equal(got_query, want_query)
            ):
                found.append(f"{label}: outputs or gradients differ")
            if (queries == 1) == ("Unbind" in type(got_fn).__name__):
                found.append(f"{label}: switch on ran {type(got_fn).__name__}")
    return found


def _findings(check: str, arg: str) -> list[str]:
    return probe_findings(_PROBE.format(check=check, args=repr(arg)), _MARKER)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_the_packed_swiglu_gradient_is_bit_equal(dtype_name):
    assert _findings("swiglu_packed_findings", dtype_name) == []


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_the_one_query_residual_read_gradient_is_bit_equal(dtype_name):
    assert _findings("residual_read_findings", dtype_name) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
