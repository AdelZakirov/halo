"""``F.rms_norm(x, weight.float(), eps).to(dtype)`` over fp32 rows on CUDA as one Triton kernel each way, summing in the
order of torch's vectorized RMS-norm kernels, so the output and the input gradient equal torch's bit for bit while the
cast runs inside the norm. The weight gradient is torch's own."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Threads per row of torch's vectorized RMS-norm kernels (four warps), each reading four floats at a time: each lane sums
# its vectors in that order and the lanes reduce in the kernels' warp-shuffle tree. Pinned with torch 2.11.
LANES = tl.constexpr(128)
VECTOR = tl.constexpr(4)
# The address alignment torch's vectorized kernels need on a contiguous input; anywhere else torch sums another way.
_VECTOR_BYTES = 16


@triton.jit
def _lane_tree(lanes):
    """The sum of the lanes in a warp shuffle-down tree within each of the four warps, then warps 0+2 and 1+3, then the
    two."""
    s = tl.sum(tl.reshape(lanes, [LANES // 32, 2, 16]), 1)
    s = tl.sum(tl.reshape(s, [LANES // 32, 2, 8]), 1)
    s = tl.sum(tl.reshape(s, [LANES // 32, 2, 4]), 1)
    s = tl.sum(tl.reshape(s, [LANES // 32, 2, 2]), 1)
    s = tl.sum(s, 1)
    s = tl.sum(tl.reshape(s, [2, 2]), 0)
    return tl.sum(s, 0)


@triton.jit
def _vector_parts(tile):
    """The four ``[LANES]`` columns of a ``[LANES, VECTOR]`` tile."""
    even, odd = tl.split(tl.reshape(tile, [LANES, 2, 2]))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    return first, second, third, fourth


@triton.jit
def _forward(
    x_ptr, x_row_stride, w_ptr, y_ptr, rstd_ptr, eps, N: tl.constexpr, ITERS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * x_row_stride
    lane = tl.arange(0, LANES)
    squares = tl.zeros([LANES], tl.float32)
    for it in tl.static_range(ITERS):
        vector = it * LANES + lane
        offsets = vector[:, None] * VECTOR + tl.arange(0, VECTOR)[None, :]
        x0, x1, x2, x3 = _vector_parts(tl.load(x_row + offsets, mask=(vector < N // VECTOR)[:, None], other=0.0))
        squares = tl.fma(x0, x0, squares)
        squares = tl.fma(x1, x1, squares)
        squares = tl.fma(x2, x2, squares)
        squares = tl.fma(x3, x3, squares)
    rstd = tl.math.rsqrt(tl.math.div_rn(_lane_tree(squares), N * 1.0) + eps)
    tl.store(rstd_ptr + row, rstd)
    cols = tl.arange(0, BLOCK)
    in_row = cols < N
    x = tl.load(x_row + cols, mask=in_row, other=0.0)
    w = tl.load(w_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * N + cols, (w * (rstd * x)).to(y_ptr.dtype.element_ty), mask=in_row)


@triton.jit
def _backward(
    dy_ptr, dy_row_stride, x_ptr, x_row_stride, w_ptr, rstd_ptr, dx_ptr,
    N: tl.constexpr, ITERS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * x_row_stride
    dy_row = dy_ptr + row * dy_row_stride
    rstd = tl.load(rstd_ptr + row)
    lane = tl.arange(0, LANES)
    stats = tl.zeros([LANES], tl.float32)
    for it in tl.static_range(ITERS):
        vector = it * LANES + lane
        offsets = vector[:, None] * VECTOR + tl.arange(0, VECTOR)[None, :]
        in_row = (vector < N // VECTOR)[:, None]
        x0, x1, x2, x3 = _vector_parts(tl.load(x_row + offsets, mask=in_row, other=0.0))
        d0, d1, d2, d3 = _vector_parts(tl.load(dy_row + offsets, mask=in_row, other=0.0).to(tl.float32))
        g0, g1, g2, g3 = _vector_parts(tl.load(w_ptr + offsets, mask=in_row, other=0.0).to(tl.float32))
        stats = tl.fma(d0 * g0 * x0, rstd, stats)
        stats = tl.fma(d1 * g1 * x1, rstd, stats)
        stats = tl.fma(d2 * g2 * x2, rstd, stats)
        stats = tl.fma(d3 * g3 * x3, rstd, stats)
    stats_sum = _lane_tree(stats)
    width = N * 1.0
    cols = tl.arange(0, BLOCK)
    in_row = cols < N
    x = tl.load(x_row + cols, mask=in_row, other=0.0)
    dy = tl.load(dy_row + cols, mask=in_row, other=0.0).to(tl.float32)
    g = tl.load(w_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
    dx = width * g * dy - x * rstd * stats_sum
    tl.store(dx_ptr + row * N + cols, dx * (tl.math.div_rn(1.0, width) * rstd), mask=in_row)


def supports_rms_norm_cast(hidden_states: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """Whether :func:`rms_norm_cast` equals torch's norm on these operands: fp32 rows on CUDA, a width divisible by four
    and inputs torch's vectorized kernels read, which a contiguous input or an fp32 weight at an address off 16 bytes is
    not."""
    width = hidden_states.shape[-1]
    return (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.float32
        and weight is not None
        and weight.shape == (width,)
        and weight.is_contiguous()
        and weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and width % VECTOR.value == 0
        and (not hidden_states.is_contiguous() or hidden_states.data_ptr() % _VECTOR_BYTES == 0)
        and (weight.dtype != torch.float32 or weight.data_ptr() % _VECTOR_BYTES == 0)
    )


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    """``[rows, width]`` with unit column stride, a view where the leading dims collapse."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


def _launch_shape(width: int) -> dict:
    return {
        "N": width,
        "ITERS": triton.cdiv(width // VECTOR.value, LANES.value),
        "BLOCK": triton.next_power_of_2(width),
    }


class _RmsNormCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight, eps, dtype):
        rows = _rows(hidden_states)
        output = torch.empty(rows.shape, dtype=dtype, device=rows.device)
        rstd = torch.empty(rows.shape[0], dtype=torch.float32, device=rows.device)
        if rows.numel():
            _forward[(rows.shape[0],)](
                rows, rows.stride(0), weight, output, rstd, eps, **_launch_shape(rows.shape[1]),
                num_warps=4, enable_fp_fusion=False,
            )  # fmt: skip
        ctx.save_for_backward(hidden_states, weight, rstd)
        return output.view(hidden_states.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        hidden_states, weight, rstd = ctx.saved_tensors
        width = hidden_states.shape[-1]
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            rows, grad_rows = _rows(hidden_states), _rows(grad_output)
            grad_input = torch.empty(rows.shape, dtype=torch.float32, device=rows.device)
            if rows.numel():
                _backward[(rows.shape[0],)](
                    grad_rows, grad_rows.stride(0), rows, rows.stride(0), weight, rstd, grad_input,
                    **_launch_shape(width), num_warps=4, enable_fp_fusion=False,
                )  # fmt: skip
            grad_input = grad_input.view(hidden_states.shape)
        if ctx.needs_input_grad[1]:
            _, grad_weight = torch.ops.aten._fused_rms_norm_backward(
                grad_output.float(),
                hidden_states,
                [width],
                rstd.view(*hidden_states.shape[:-1], 1),
                weight.float(),
                [False, True],
            )
            grad_weight = grad_weight.to(weight.dtype)
        return grad_input, grad_weight, None, None


def rms_norm_cast(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``F.rms_norm(hidden_states, (width,), weight.float(), eps).to(dtype)`` bit for bit, forward and backward, on
    operands :func:`supports_rms_norm_cast` accepts."""
    return _RmsNormCast.apply(hidden_states, weight, eps, dtype)
