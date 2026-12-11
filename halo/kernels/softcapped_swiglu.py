"""Inkling 2's softcapped SwiGLU, ``tanh(gate / c_gate) * c_gate * sigmoid(gate) * tanh(up / c_up) * c_up`` in fp32,
from one packed ``[gate | up]`` tensor, as one Triton kernel each way. Each kernel repeats op for op the code Inductor
generates for the module under ``HALO_INKLING2_COMPILE``, a softcap's division as a multiply by its reciprocal, so the
output and the gradient equal the compiled module's bit for bit; the gradient is written as one packed tensor. Given
the rows' routing weights, the backward also returns their gradient, so an expert need not hold its output for it."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

# One program's tile of each half, rows by columns, and its warps: the fastest exact tiling forward and backward on one
# H100 NVL at 131,072 rows of Inkling-2-Mini's width.
SOFTCAPPED_SWIGLU_BLOCK_ROWS = 16
SOFTCAPPED_SWIGLU_BLOCK_COLS = 128
SOFTCAPPED_SWIGLU_WARPS = 8
# The dtypes the kernels are tested in, bit for bit against the compiled module.
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _activation(
    gate, up, GATE_SCALE: tl.constexpr, GATE_CAP: tl.constexpr, UP_SCALE: tl.constexpr, UP_CAP: tl.constexpr
):
    """Inductor's forward, one name per temporary of its code, so the compiler contracts the same multiplies."""
    tmp1 = gate.to(tl.float32)
    tmp2 = tl.full([1], GATE_SCALE, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = tanh(tmp3)
    tmp5 = tl.full([1], GATE_CAP, tl.float32)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.sigmoid(tmp1)
    tmp8 = tmp6 * tmp7
    tmp10 = up.to(tl.float32)
    tmp11 = tl.full([1], UP_SCALE, tl.float32)
    tmp12 = tmp10 * tmp11
    tmp13 = tanh(tmp12)
    tmp14 = tl.full([1], UP_CAP, tl.float32)
    tmp15 = tmp13 * tmp14
    return tmp8 * tmp15


@triton.jit
def _activation_backward(
    grad, gate, up, GATE_SCALE: tl.constexpr, GATE_CAP: tl.constexpr, UP_SCALE: tl.constexpr, UP_CAP: tl.constexpr
):
    """Inductor's backward: the gradients of ``gate`` and ``up``."""
    tmp1 = grad.to(tl.float32)
    tmp3 = gate.to(tl.float32)
    tmp4 = tl.full([1], GATE_SCALE, tl.float32)
    tmp5 = tmp3 * tmp4
    tmp6 = tanh(tmp5)
    tmp7 = tl.full([1], GATE_CAP, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = tl.sigmoid(tmp3)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp1 * tmp10
    tmp12 = tl.full([1], UP_CAP, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp15 = up.to(tl.float32)
    tmp16 = tl.full([1], UP_SCALE, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tanh(tmp17)
    tmp19 = tmp18 * tmp18
    tmp20 = tl.full([1], 1.0, tl.float32)
    tmp21 = tmp20 - tmp19
    tmp22 = tmp13 * tmp21
    tmp23 = tmp22 * tmp16
    tmp25 = tmp18 * tmp12
    tmp26 = tmp1 * tmp25
    tmp27 = tmp26 * tmp8
    tmp28 = tmp20 - tmp9
    tmp29 = tmp9 * tmp28
    tmp30 = tmp27 * tmp29
    tmp31 = tmp26 * tmp9
    tmp32 = tmp31 * tmp7
    tmp33 = tmp6 * tmp6
    tmp34 = tmp20 - tmp33
    tmp35 = tmp32 * tmp34
    tmp36 = tmp35 * tmp4
    tmp37 = tmp30 + tmp36
    return tmp37, tmp23


@triton.jit
def _tile(rows, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    """One program's rows (int64), columns of a half, and mask."""
    row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)[:, None]
    col = (tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS))[None, :]
    return row, col, (row < rows) & (col < WIDTH)


@triton.jit(do_not_specialize=["rows"])
def _forward(
    gate_up_ptr, out_ptr, rows, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
    GATE_SCALE: tl.constexpr, GATE_CAP: tl.constexpr, UP_SCALE: tl.constexpr, UP_CAP: tl.constexpr,
):  # fmt: skip
    row, col, mask = _tile(rows, WIDTH, BLOCK_ROWS, BLOCK_COLS)
    gate = gate_up_ptr + row * (2 * WIDTH) + col
    output = _activation(
        tl.load(gate, mask=mask), tl.load(gate + WIDTH, mask=mask), GATE_SCALE, GATE_CAP, UP_SCALE, UP_CAP
    )
    tl.store(out_ptr + row * WIDTH + col, output, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _backward(
    grad_ptr, gate_up_ptr, grad_gate_up_ptr, row_dot_ptr, rows, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr, GATE_SCALE: tl.constexpr, GATE_CAP: tl.constexpr, UP_SCALE: tl.constexpr,
    UP_CAP: tl.constexpr, ROW_DOT: tl.constexpr,
):  # fmt: skip
    """The packed ``gate_up`` gradient; with ``ROW_DOT`` also ``<grad, output>`` over each row's columns of this
    program, into ``row_dot[row, column block]``, the output rounded to its stored dtype as the forward wrote it."""
    row, col, mask = _tile(rows, WIDTH, BLOCK_ROWS, BLOCK_COLS)
    packed = row * (2 * WIDTH) + col
    grad = tl.load(grad_ptr + row * WIDTH + col, mask=mask)
    gate = tl.load(gate_up_ptr + packed, mask=mask)
    up = tl.load(gate_up_ptr + packed + WIDTH, mask=mask)
    grad_gate, grad_up = _activation_backward(grad, gate, up, GATE_SCALE, GATE_CAP, UP_SCALE, UP_CAP)
    tl.store(grad_gate_up_ptr + packed, grad_gate, mask=mask)
    tl.store(grad_gate_up_ptr + packed + WIDTH, grad_up, mask=mask)
    if ROW_DOT:
        output = _activation(gate, up, GATE_SCALE, GATE_CAP, UP_SCALE, UP_CAP)
        output = output.to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        # Masked lanes load undefined values, which a product could turn into NaN.
        product = tl.where(mask, grad.to(tl.float32) * output, 0.0)
        tl.store(
            row_dot_ptr + row * tl.num_programs(1) + tl.program_id(1),
            tl.sum(product, axis=1, keep_dims=True),
            mask=row < rows,
        )


def find_packed_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor | None:
    """The contiguous CUDA ``[..., 2 * width]`` tensor whose two halves ``gate`` and ``up`` are, as ``chunk(2, -1)``
    makes them, or ``None``. Its gradient then needs no concatenation of the halves' gradients. Halves whose
    ``requires_grad`` differs from the tensor's are refused: the kernel's output is tracked as the tensor is."""
    base = gate._base
    if base is None or up._base is not base or gate.shape != up.shape:
        return None
    width = gate.shape[-1]
    return (
        base
        if (
            base.is_cuda
            and base.dtype in _DTYPES
            and base.is_contiguous()
            and base.shape == (*gate.shape[:-1], 2 * width)
            and gate.stride() == base.stride() == up.stride()
            and gate.data_ptr() == base.data_ptr()
            and up.data_ptr() == base.data_ptr() + width * base.element_size()
            and gate.requires_grad == up.requires_grad == base.requires_grad
        )
        else None
    )


def _launch(kernel, rows: int, width: int, *args, gate_softcap: float, up_softcap: float, **constexprs) -> None:
    grid = (triton.cdiv(rows, SOFTCAPPED_SWIGLU_BLOCK_ROWS), triton.cdiv(width, SOFTCAPPED_SWIGLU_BLOCK_COLS))
    kernel[grid](
        *args, rows, width, SOFTCAPPED_SWIGLU_BLOCK_ROWS, SOFTCAPPED_SWIGLU_BLOCK_COLS,
        # Inductor's reciprocal of a constant divisor.
        1.0 / gate_softcap, gate_softcap, 1.0 / up_softcap, up_softcap,
        num_warps=SOFTCAPPED_SWIGLU_WARPS, **constexprs,
    )  # fmt: skip


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, routing_weights, gate_softcap, up_softcap):
        width = gate_up.shape[-1] // 2
        rows = gate_up.numel() // (2 * width)
        if not (gate_up.is_cuda and gate_up.is_contiguous() and gate_up.dtype in _DTYPES):
            raise ValueError(
                f"softcapped_swiglu indexes gate_up as one contiguous CUDA tensor of rows in one of {_DTYPES}; got "
                f"device={gate_up.device}, dtype={gate_up.dtype}, strides {gate_up.stride()}. Pass gate_up.contiguous() "
                f"on CUDA in a supported dtype."
            )
        if routing_weights is not None and routing_weights.shape != (rows,):
            raise ValueError(
                f"softcapped_swiglu takes one routing weight a row: {rows} rows of gate_up {tuple(gate_up.shape)}, "
                f"routing_weights {tuple(routing_weights.shape)}."
            )
        output = torch.empty((*gate_up.shape[:-1], width), dtype=gate_up.dtype, device=gate_up.device)
        if rows:
            _launch(_forward, rows, width, gate_up, output, gate_softcap=gate_softcap, up_softcap=up_softcap)
        ctx.save_for_backward(gate_up, routing_weights)
        ctx.softcaps = gate_softcap, up_softcap
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gate_up, routing_weights = ctx.saved_tensors
        gate_softcap, up_softcap = ctx.softcaps
        width = gate_up.shape[-1] // 2
        rows = gate_up.numel() // (2 * width)
        weight_grad = ctx.needs_input_grad[1]
        grad_gate_up = torch.empty_like(gate_up)
        # One partial sum a row and column block, summed below in a fixed order rather than by atomics; unread without
        # the weights' gradient.
        row_dots = (
            gate_up.new_empty((rows, triton.cdiv(width, SOFTCAPPED_SWIGLU_BLOCK_COLS)), dtype=torch.float32)
            if weight_grad
            else grad_gate_up
        )
        if rows:
            _launch(
                _backward, rows, width, grad_output.contiguous(), gate_up, grad_gate_up, row_dots,
                gate_softcap=gate_softcap, up_softcap=up_softcap, ROW_DOT=weight_grad,
            )  # fmt: skip
        if not weight_grad:
            return grad_gate_up, None, None, None
        weights = routing_weights.float()
        # A zero weight leaves nothing to divide out; it is a score that underflowed, whose own derivative is zero, so
        # its gradient reaches no logit whatever its value.
        grad_weights = torch.where(weights == 0, 0.0, row_dots.sum(-1) / weights)
        return grad_gate_up, grad_weights.to(routing_weights.dtype), None, None


def softcapped_swiglu(
    gate_up: torch.Tensor, gate_softcap: float, up_softcap: float, *, routing_weights: torch.Tensor | None = None
) -> torch.Tensor:
    """The compiled ``Inkling2SoftcappedSwiGLU`` over ``gate_up``'s two halves bit for bit, forward and backward, on a
    tensor :func:`find_packed_gate_up` returns. ``routing_weights``, one non-negative weight ``w`` a row, leave the
    output as it is and get ``<grad, output> / w`` a row as their gradient, zero where ``w`` is. That is their gradient in
    ``w * down(output)`` for a linear, bias-free ``down``, whose backward hands this function ``w`` times ``down``
    transposed over the gradient."""
    return _SoftcappedSwiGLU.apply(gate_up, routing_weights, gate_softcap, up_softcap)
