"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm_few_rows import FEW_ROWS_MAX_MEAN_ROWS, grouped_mm_few_rows
from halo.kernels.grouped_mm_quack import grouped_mm_quack, uses_quack_grouped_mm

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def _grouped_mm_rows(mat_a, mat_b, offs):
    """Row-grouped ``F.grouped_mm`` (2D ``mat_a``, 3D ``mat_b``). A call :func:`uses_quack_grouped_mm` admits runs
    QuACK's kernel, bit-equal. Else under ``HALO_GROUPED_MM_FEW_ROWS`` a bf16 call with at most
    ``FEW_ROWS_MAX_MEAN_ROWS`` mean rows per group runs the Triton kernel: the same fp32 accumulation, not bit-equal."""
    if uses_quack_grouped_mm(mat_a, mat_b, offs):
        return grouped_mm_quack(mat_a, mat_b, offs)
    if (
        offs is not None
        and mat_a.is_cuda
        and mat_a.dim() == 2
        and mat_b.dim() == 3
        and mat_a.dtype == mat_b.dtype == torch.bfloat16
        and mat_a.shape[0] <= FEW_ROWS_MAX_MEAN_ROWS * mat_b.shape[0]
        and env_flag("HALO_GROUPED_MM_FEW_ROWS", False)
    ):
        return grouped_mm_few_rows(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _grouped_mm_rows(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        # ``grad_a`` reads the weights and ``grad_b`` the activations: a frozen bank (a LoRA run's experts) never reads
        # the activations again, which at top-8 are eight rows per token held per layer for nothing.
        ctx.save_for_backward(
            mat_a if ctx.needs_input_grad[1] else None, mat_b if ctx.needs_input_grad[0] else None, offs
        )
        return _grouped_mm_rows(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
