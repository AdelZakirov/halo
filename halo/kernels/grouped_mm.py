"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires; the forward
and the input gradient take Halo's Triton kernel where ``HALO_GROUPED_MM_TRITON`` turns it on."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.grouped_mm_triton import grouped_mm_triton, uses_grouped_mm_triton

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def rows_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """``[rows, K]`` rows stacked by group times ``[E, K, N]`` weights. Halo's Triton kernel takes the calls torch would
    run on its small tile, where :func:`uses_grouped_mm_triton` takes the operands, so the EP warm-up's two row counts
    still reach every kernel; any other call runs ``F.grouped_mm``."""
    if (
        offs is not None
        and mat_b.dim() == 3
        # Past this mean torch's large tile is the faster on an H200.
        and mat_a.shape[0] <= mat_b.shape[0] * GROUPED_MM_SMALL_TILE_DIM
        and uses_grouped_mm_triton(mat_a, mat_b, offs)
    ):
        return grouped_mm_triton(mat_a, mat_b, offs)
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
    grad_a = rows_grouped_mm(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast. Each operand is
    saved only for the other's gradient, so frozen experts keep no activation for their backward. Without
    ``compute_output`` the forward runs no GEMM and returns the result uninitialized; the backward is the same."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, compute_output):
        if offs is not None:
            offs = offs.to(torch.int32)
        needs_a, needs_b = ctx.needs_input_grad[:2]
        ctx.save_for_backward(mat_a if needs_b else None, mat_b if needs_a else None, offs)
        if not compute_output:
            return mat_a.new_empty(mat_a.shape[0], mat_b.shape[-1])
        return rows_grouped_mm(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None, None


def grouped_mm(mat_a, mat_b, *, offs=None, compute_output: bool = True):
    """``compute_output=False`` takes ``[rows, K]`` rows times ``[E, K, N]`` weights and returns the ``[rows, N]``
    result uninitialized, with the backward of the product: for a caller whose output's consumers read no value of it
    in their backward and leave their own outputs unread."""
    if not compute_output and (mat_a.dim() != 2 or mat_b.dim() != 3 or offs is None):
        raise ValueError(
            f"grouped_mm(compute_output=False) shapes its uninitialized result from [rows, K] rows grouped by offs "
            f"times [E, K, N] weights, but got rows of shape {tuple(mat_a.shape)}, weights of shape "
            f"{tuple(mat_b.shape)} and offs={'set' if offs is not None else None}."
        )
    return _GroupedMMFunction.apply(mat_a, mat_b, offs, compute_output)
