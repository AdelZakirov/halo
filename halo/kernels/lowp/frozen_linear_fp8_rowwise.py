"""A frozen ``nn.Linear`` weight as e4m3 with one fp32 scale per row, multiplied on torch's SM90 FP8 GEMM
(``torch._scaled_mm``, rowwise scales, fp32 accumulation): the weight is held twice, once per GEMM operand order, so
the output and the input gradient both read a K-major copy; the activation or gradient rows are cast with one scale a
row per GEMM."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.quantization import E4M3_MAX

_E4M3_MAX = tl.constexpr(E4M3_MAX)
# One row on two warps a cast program keeps a 2,304-wide row in registers.
_CAST_WARPS = 2


@triton.jit(do_not_specialize=["rows"])
def _cast_rows_kernel(x_ptr, out_ptr, scale_ptr, rows, WIDTH: tl.constexpr, WIDTH_POW2: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH_POW2)
    mask = col < WIDTH
    x = tl.load(x_ptr + row * WIDTH + col, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 0, amax / _E4M3_MAX, 1.0)
    tl.store(out_ptr + row * WIDTH + col, (x / scale).to(tl.float8e4nv), mask=mask)
    tl.store(scale_ptr + row, scale)


def cast_rows_to_e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Contiguous ``[rows, W]`` as e4m3 under one fp32 scale a row (``amax / 448``), and the ``[rows]`` scales."""
    rows, width = x.shape
    out = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    if rows:
        _cast_rows_kernel[(rows,)](
            x, out, scale, rows, WIDTH=width, WIDTH_POW2=triton.next_power_of_2(width), num_warps=_CAST_WARPS
        )
    return out, scale


class FrozenRowwiseFP8Linear(NamedTuple):
    """An ``[out, in]`` weight as two e4m3 copies: ``forward`` ``[out, in]`` with a scale per output for ``x @ W^T``,
    ``backward`` ``[in, out]`` with a scale per input for ``grad @ W``."""

    forward: torch.Tensor
    forward_scale: torch.Tensor
    backward: torch.Tensor
    backward_scale: torch.Tensor


def build_frozen_rowwise_fp8_linear(weight: torch.Tensor) -> FrozenRowwiseFP8Linear:
    """Cast ``weight`` ``[out, in]`` (CUDA bf16) once; the result holds no reference to it."""
    forward, forward_scale = cast_rows_to_e4m3(weight.contiguous())
    backward, backward_scale = cast_rows_to_e4m3(weight.t().contiguous())
    return FrozenRowwiseFP8Linear(forward, forward_scale, backward, backward_scale)


def _scaled_mm(rows: torch.Tensor, operand: torch.Tensor, operand_scale: torch.Tensor) -> torch.Tensor:
    data, row_scale = cast_rows_to_e4m3(rows.contiguous())
    # Hopper's fast FP8 accumulation adds about 8x the summation error of fp32 here and shrinks the outputs toward zero
    # on average, a bias the LoRA's training carries from step to step; fp32 accumulation costs under 1% of a step.
    return torch._scaled_mm(
        data, operand.t(), row_scale[:, None], operand_scale[None, :], out_dtype=rows.dtype, use_fast_accum=False
    )


def rowwise_fp8_linear(rows: torch.Tensor, weight: FrozenRowwiseFP8Linear) -> torch.Tensor:
    """``[T, out]``: the ``[T, in]`` rows times the frozen weight's transpose, in the rows' dtype; no autograd."""
    return _scaled_mm(rows, weight.forward, weight.forward_scale)


def rowwise_fp8_linear_input_grad(grad: torch.Tensor, weight: FrozenRowwiseFP8Linear) -> torch.Tensor:
    """``[T, in]``: the ``[T, out]`` output gradient times the frozen weight, in the gradient's dtype."""
    return _scaled_mm(grad, weight.backward, weight.backward_scale)
