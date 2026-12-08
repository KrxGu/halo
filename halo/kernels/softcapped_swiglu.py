"""Inkling 2's softcapped SwiGLU, ``tanh(gate / cg) * cg * sigmoid(gate) * tanh(up / cu) * cu`` computed in fp32 and
cast back to the input dtype, as one Triton kernel per direction. Eager runs about ten fp32 elementwise passes, each
saving a plane for backward; this reads gate and up once, saves only them, and writes one input-dtype output (and, in
backward, one input-dtype gradient each). Rows may be strided, so a view into a fused projection is read in place."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def tanh(x):
    """Without ``libdevice.tanh``, which the Triton interpreter lacks; absolute error about 6e-8, far under the bf16
    rounding of the result."""
    e = tl.exp(-2.0 * tl.abs(x))
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x < 0, -t, t)


@triton.jit
def _terms(gate, up, gate_cap, up_cap):
    gate_tanh, up_tanh, sig = tanh(gate / gate_cap), tanh(up / up_cap), tl.sigmoid(gate)
    return gate_tanh, up_tanh, sig, gate_tanh * gate_cap * sig, up_tanh * up_cap


# ``n_rows`` changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_cap,
    up_cap,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        _, _, _, gated, capped_up = _terms(gate, up, gate_cap, up_cap)
        tl.store(out_ptr + row * width + cols, (gated * capped_up).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_grad,
    gate_cap,
    up_cap,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        gate_tanh, up_tanh, sig, gated, capped_up = _terms(gate, up, gate_cap, up_cap)
        # d/dg (cg * tanh(g / cg)) = 1 - tanh^2; d/dg sigmoid = s * (1 - s).
        dgate = dout * capped_up * ((1.0 - gate_tanh * gate_tanh) * sig + gated * (1.0 - sig))
        dup = dout * gated * (1.0 - up_tanh * up_tanh)
        tl.store(dgate_ptr + row * stride_grad + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + row * stride_grad + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)


def _rows(t: torch.Tensor) -> torch.Tensor:
    t = t.reshape(-1, t.shape[-1])
    return t if t.stride(-1) == 1 else t.contiguous()


def _launch(kernel, n_rows: int, width: int, *args) -> None:
    """Keyed on the width alone, so a small warm-up call compiles the binary a full one runs."""
    block, rows = (1024, 4) if width <= 1024 else (512, 8)
    kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, block))](*args, BLOCK=block, ROWS=rows)


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        gate2d, up2d = _rows(gate), _rows(up)
        n_rows, width = gate2d.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        if out.numel():
            _launch(
                _fwd_kernel,
                n_rows,
                width,
                gate2d,
                up2d,
                out,
                n_rows,
                width,
                gate2d.stride(0),
                up2d.stride(0),
                gate_cap,
                up_cap,
            )
        ctx.save_for_backward(gate2d, up2d)
        ctx.caps, ctx.shape = (gate_cap, up_cap), gate.shape
        return out.view(gate.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        n_rows, width = gate.shape
        dgate = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        dup = torch.empty((n_rows, width), device=up.device, dtype=up.dtype)
        if dgate.numel():
            grad = grad_out.contiguous().view(n_rows, width)
            _launch(
                _bwd_kernel,
                n_rows,
                width,
                gate,
                up,
                grad,
                dgate,
                dup,
                n_rows,
                width,
                gate.stride(0),
                up.stride(0),
                width,
                *ctx.caps,
            )
        return dgate.view(ctx.shape), dup.view(ctx.shape), None, None


class _SoftcappedSwiGLUPacked(torch.autograd.Function):
    """The same kernels over one ``[..., 2M]`` ``[gate | up]`` tensor: the halves are read by offset, and backward
    writes both gradients into one ``[..., 2M]`` buffer, so autograd has no split to concatenate back."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        packed = _rows(gate_up)
        n_rows, width = packed.shape[0], packed.shape[1] // 2
        gate, up = packed[:, :width], packed[:, width:]
        out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
        if out.numel():
            _launch(
                _fwd_kernel,
                n_rows,
                width,
                gate,
                up,
                out,
                n_rows,
                width,
                packed.stride(0),
                packed.stride(0),
                gate_cap,
                up_cap,
            )
        ctx.save_for_backward(packed)
        ctx.caps, ctx.shape = (gate_cap, up_cap), gate_up.shape
        return out.view(*gate_up.shape[:-1], width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (packed,) = ctx.saved_tensors
        n_rows, width = packed.shape[0], packed.shape[1] // 2
        dpacked = torch.empty((n_rows, 2 * width), device=packed.device, dtype=packed.dtype)
        if dpacked.numel():
            grad = grad_out.contiguous().view(n_rows, width)
            _launch(
                _bwd_kernel,
                n_rows,
                width,
                packed[:, :width],
                packed[:, width:],
                grad,
                dpacked[:, :width],
                dpacked[:, width:],
                n_rows,
                width,
                packed.stride(0),
                packed.stride(0),
                2 * width,
                *ctx.caps,
            )
        return dpacked.view(ctx.shape), None, None


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """``(tanh(gate.float() / gate_cap) * gate_cap * sigmoid(gate.float()) * tanh(up.float() / up_cap) * up_cap)
    .to(gate.dtype)``; the gradients of gate and up come back in their dtype. CUDA, or CPU under the Triton interpreter."""
    return _SoftcappedSwiGLU.apply(gate, up, float(gate_cap), float(up_cap))


def softcapped_swiglu_packed(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """:func:`softcapped_swiglu` over ``gate_up.chunk(2, dim=-1)``, value for value, with the gradient of ``gate_up``
    written as one tensor (``HALO_SWIGLU_PACKED_GRAD``)."""
    return _SoftcappedSwiGLUPacked.apply(gate_up, float(gate_cap), float(up_cap))
