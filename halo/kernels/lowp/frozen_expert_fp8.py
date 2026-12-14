"""Inkling 2's frozen expert FFN on DeepGEMM's FP8 kernels, every row in DeepGEMM's padded expert layout from the
gather to the combine: tokens are cast to e4m3 as they are gathered, the softcapped SwiGLU writes e4m3, and the
weighted combine reads the down projection's rows where the GEMM wrote them; the backward runs the same layout. Each
weight is cast once per 128x128 block for the run. Nothing is read back to the host, so a CUDA graph captures it."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.lowp.deepgemm import ensure_contiguous_alignment, require_deepgemm
from halo.kernels.lowp.deepgemm_cast_triton import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    TILE,
    cast_rows_to_fp8,
    cast_token_rows_to_fp8,
    cast_weight_blocks_to_fp8,
    packed_ue8m0_scales,
    store_packed_ue8m0,
    ue8m0_scale,
)
from halo.kernels.lowp.fake_quant_triton import mul_rn
from halo.kernels.lowp.quantization import E4M3_MAX
from halo.kernels.moe_permute import gather_reduce_rows

# Slots a layout program places.
_LAYOUT_SLOTS, _LAYOUT_WARPS = 256, 4
# The SwiGLU kernels' rows a program and warps, timed on one B300 at Inkling-2-Mini's width.
_SWIGLU_ROWS, _SWIGLU_WARPS = 16, 2
_SWIGLU_BACKWARD_ROWS, _SWIGLU_BACKWARD_WARPS = 8, 4
# What the kernels read of the casts' constants, which a kernel reads only as constexprs.
_TILE, _E4M3_MAX = tl.constexpr(TILE), tl.constexpr(E4M3_MAX)
_ACTIVATION_FLOOR, _GRADIENT_FLOOR = tl.constexpr(REFERENCE_AMAX_FLOOR), tl.constexpr(GRADIENT_AMAX_FLOOR)


class FrozenFP8Weight(NamedTuple):
    """One ``[E, K, N]`` weight as e4m3 with UE8M0 scales per 128x128 block, as DeepGEMM's two operands: ``forward``
    multiplies ``[M, K]`` rows into ``[M, N]``, ``backward`` ``[M, N]`` gradients into ``[M, K]``. Both read one copy."""

    forward: tuple[torch.Tensor, torch.Tensor]
    backward: tuple[torch.Tensor, torch.Tensor]


class FrozenFP8Experts(NamedTuple):
    """A layer's frozen ``gate_up`` ``[E, H, 2M]`` and ``down`` ``[E, M, H]`` and its SwiGLU's two softcaps."""

    gate_up: FrozenFP8Weight
    down: FrozenFP8Weight
    gate_softcap: float
    up_softcap: float


class _ExpertRows(NamedTuple):
    """Where each routed slot sits in DeepGEMM's padded layout: ``ends`` the int32 PSUM group ends, ``src`` the token
    of each row (-1 on padding), ``weights`` each row's fp32 routing weight, ``rows`` the row of each sorted slot and
    ``token_rows`` ``[T, top_k]`` each token's rows, ``capacity`` (past every row any routing reaches) where a token
    has no route."""

    ends: torch.Tensor
    src: torch.Tensor
    weights: torch.Tensor
    rows: torch.Tensor
    token_rows: torch.Tensor
    capacity: int
    expected_rows: int


def build_frozen_fp8_weight(weight: torch.Tensor) -> FrozenFP8Weight:
    """Cast ``weight`` ``[E, K, N]`` (CUDA, K and N multiples of 128) once; the result holds no reference to it."""
    deep_gemm = require_deepgemm()
    experts, k, n = weight.shape
    if k % TILE or n % TILE:
        raise ValueError(
            f"the frozen FP8 experts take weights whose two matrix dimensions are multiples of {TILE}, got "
            f"{tuple(weight.shape)}"
        )
    data, sf = cast_weight_blocks_to_fp8(weight)
    forward_sf = deep_gemm.transform_sf_into_required_layout(
        sf.transpose(1, 2).contiguous(), n, k, (1, TILE, TILE), experts, False, False
    )
    backward_sf = deep_gemm.transform_sf_into_required_layout(sf, k, n, (1, TILE, TILE), experts, False, False)
    return FrozenFP8Weight((data.transpose(1, 2), forward_sf), (data, backward_sf))


@triton.jit
def _fast_tanh(x):
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit(do_not_specialize=["slots", "capacity"])
def _layout_kernel(
    offs_ptr, expert_ptr, token_ptr, weight_ptr, inv_ptr, ends_ptr, src_ptr, rows_ptr, row_weight_ptr,
    token_rows_ptr, slots, capacity, EXPERTS: tl.constexpr, EXPERTS_POW2: tl.constexpr, SLOTS: tl.constexpr,
):  # fmt: skip
    """Expert ``e``'s rows start at the 128-aligned end of expert ``e - 1``'s, so sorted slot ``s`` lands on row
    ``s + shift[e]``. Each program derives the shifts from the group ends itself, so one launch places every slot."""
    e = tl.arange(0, EXPERTS_POW2)
    on = e < EXPERTS
    end = tl.load(offs_ptr + e, mask=on, other=0)
    start = tl.load(offs_ptr + e - 1, mask=on & (e > 0), other=0)
    count = tl.where(on, end - start, 0)
    padded = (count + _TILE - 1) // _TILE * _TILE
    padded_start = tl.cumsum(padded, axis=0) - padded
    shift = padded_start - start
    if tl.program_id(0) == 0:
        tl.store(ends_ptr + e, padded_start + count, mask=on)
    s = tl.program_id(0) * SLOTS + tl.arange(0, SLOTS)
    live = s < slots
    expert = tl.load(expert_ptr + s, mask=live, other=0)
    row = s + tl.gather(shift, expert.to(tl.int32), axis=0)
    tl.store(rows_ptr + s, row, mask=live)
    tl.store(src_ptr + row, tl.load(token_ptr + s, mask=live), mask=live)
    tl.store(row_weight_ptr + row, tl.load(weight_ptr + s, mask=live).to(tl.float32), mask=live)
    # The same slots as each token's k-th route; the routing sort's sentinel ``slots`` reads as no row.
    slot = tl.load(inv_ptr + s, mask=live, other=0)
    routed = slot < slots
    expert = tl.load(expert_ptr + slot, mask=live & routed, other=0)
    row = slot + tl.gather(shift, expert.to(tl.int32), axis=0)
    tl.store(token_rows_ptr + s, tl.where(routed, row, capacity), mask=live)


@triton.jit
def _swiglu_terms(gate, up, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    """``tanh(gate / c_gate)``, ``tanh(up / c_up)``, ``sigmoid(gate)`` and the softcapped SwiGLU they make, fp32."""
    gate_tanh = _fast_tanh(gate * (1.0 / GATE_CAP))
    up_tanh = _fast_tanh(up * (1.0 / UP_CAP))
    sig = tl.sigmoid(gate)
    return gate_tanh, up_tanh, sig, (GATE_CAP * gate_tanh) * sig * (UP_CAP * up_tanh)


@triton.jit
def _quantize(x, FLOOR: tl.constexpr):
    """``x`` ``[rows, 128]`` fp32 as e4m3 under one UE8M0 scale a row, as DeepGEMM's ``per_token_cast_to_fp8``."""
    scale, inv = ue8m0_scale(tl.max(tl.abs(x), axis=1), FLOOR, _E4M3_MAX)
    return mul_rn(x, inv[:, None]).to(tl.float8e4nv), scale


@triton.jit
def _live_rows(src_ptr, rows, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    return row.to(tl.int64), tl.load(src_ptr + row, mask=row < rows, other=-1) >= 0


@triton.jit(do_not_specialize=["rows"])
def _swiglu_kernel(
    gate_up_ptr, src_ptr, out_ptr, sf_ptr, rows, WIDTH: tl.constexpr, ROWS: tl.constexpr, GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr, PACKED: tl.constexpr,
):  # fmt: skip
    row, live = _live_rows(src_ptr, rows, ROWS)
    if tl.max(live.to(tl.int32), axis=0) == 0:
        return
    col = tl.program_id(1) * _TILE + tl.arange(0, _TILE)
    packed = row[:, None] * (2 * WIDTH) + col[None, :]
    gate = tl.load(gate_up_ptr + packed, mask=live[:, None], other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + packed + WIDTH, mask=live[:, None], other=0.0).to(tl.float32)
    _, _, _, out = _swiglu_terms(gate, up, GATE_CAP, UP_CAP)
    q, scale = _quantize(out, _ACTIVATION_FLOOR)
    tl.store(out_ptr + row[:, None] * WIDTH + col[None, :], q, mask=live[:, None])
    if PACKED:
        store_packed_ue8m0(sf_ptr, scale, row, live, tl.program_id(1), WIDTH // _TILE, rows)
    else:
        tl.store(sf_ptr + row * (WIDTH // _TILE) + tl.program_id(1), scale, mask=live)


@triton.jit(do_not_specialize=["rows"])
def _swiglu_backward_kernel(
    grad_ptr, gate_up_ptr, weight_ptr, src_ptr, out_ptr, sf_ptr, dot_ptr, rows, WIDTH: tl.constexpr,
    ROWS: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, ROW_DOT: tl.constexpr, PACKED: tl.constexpr,
):  # fmt: skip
    """The packed gradient of ``gate_up`` under the output scaled by each row's weight, as e4m3 with its scales; with
    ``ROW_DOT`` also ``<grad, output>`` a row, the output as :func:`_swiglu_kernel`'s e4m3 operand held it."""
    row, live = _live_rows(src_ptr, rows, ROWS)
    if tl.max(live.to(tl.int32), axis=0) == 0:
        return
    weight = tl.load(weight_ptr + row, mask=live, other=0.0)
    dot = tl.zeros((ROWS,), dtype=tl.float32)
    for group in tl.static_range(WIDTH // _TILE):
        col = group * _TILE + tl.arange(0, _TILE)
        packed = row[:, None] * (2 * WIDTH) + col[None, :]
        grad = tl.load(grad_ptr + row[:, None] * WIDTH + col[None, :], mask=live[:, None], other=0.0)
        grad = grad.to(tl.float32)
        gate = tl.load(gate_up_ptr + packed, mask=live[:, None], other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + packed + WIDTH, mask=live[:, None], other=0.0).to(tl.float32)
        gate_tanh, up_tanh, sig, out = _swiglu_terms(gate, up, GATE_CAP, UP_CAP)
        if ROW_DOT:
            q, scale = _quantize(out, _ACTIVATION_FLOOR)
            dot += tl.sum(grad * (q.to(tl.float32) * scale[:, None]), axis=1)
        grad = grad * weight[:, None]
        gated = (GATE_CAP * gate_tanh) * sig
        up_capped = UP_CAP * up_tanh
        grad_gate = grad * up_capped * sig * ((1.0 - gate_tanh * gate_tanh) + (GATE_CAP * gate_tanh) * (1.0 - sig))
        grad_up = grad * gated * (1.0 - up_tanh * up_tanh)
        q, scale = _quantize(grad_gate, _GRADIENT_FLOOR)
        tl.store(out_ptr + packed, q, mask=live[:, None])
        if PACKED:
            store_packed_ue8m0(sf_ptr, scale, row, live, group, 2 * WIDTH // _TILE, rows)
        else:
            tl.store(sf_ptr + row * (2 * WIDTH // _TILE) + group, scale, mask=live)
        q, scale = _quantize(grad_up, _GRADIENT_FLOOR)
        tl.store(out_ptr + packed + WIDTH, q, mask=live[:, None])
        if PACKED:
            store_packed_ue8m0(sf_ptr, scale, row, live, WIDTH // _TILE + group, 2 * WIDTH // _TILE, rows)
        else:
            tl.store(sf_ptr + row * (2 * WIDTH // _TILE) + WIDTH // _TILE + group, scale, mask=live)
    if ROW_DOT:
        tl.store(dot_ptr + row, dot, mask=live)


def _expert_rows(
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    offs: torch.Tensor,
    inv_map: torch.Tensor,
) -> _ExpertRows:
    slots, experts = sorted_token_idx.shape[0], offs.shape[0]
    capacity = triton.cdiv(slots + experts * (TILE - 1), TILE) * TILE
    device = offs.device
    ends = torch.empty(experts, dtype=torch.int32, device=device)
    src = torch.full((capacity,), -1, dtype=torch.int32, device=device)
    weights = torch.empty(capacity, dtype=torch.float32, device=device)
    rows = torch.empty(slots, dtype=torch.int64, device=device)
    token_rows = torch.empty(inv_map.shape, dtype=torch.int64, device=device)
    if inv_map.numel() != slots:
        raise ValueError(f"the frozen FP8 experts take every token's routes, {inv_map.numel()} slots for {slots}")
    _layout_kernel[(max(1, triton.cdiv(slots, _LAYOUT_SLOTS)),)](
        offs, sorted_expert_ids, sorted_token_idx, sorted_weights, inv_map, ends, src, rows, weights, token_rows,
        slots, capacity, EXPERTS=experts, EXPERTS_POW2=triton.next_power_of_2(experts), SLOTS=_LAYOUT_SLOTS,
        num_warps=_LAYOUT_WARPS,
    )  # fmt: skip
    return _ExpertRows(ends, src, weights, rows, token_rows, capacity, max(1, slots // experts))


def _grouped_gemm(operand: tuple[torch.Tensor, torch.Tensor], weight, ends: torch.Tensor, expected_rows: int):
    """bf16 ``[rows, N]`` of each expert's rows times its weight operand; padding rows hold garbage."""
    deep_gemm = require_deepgemm()
    ensure_contiguous_alignment()
    out = operand[0].new_empty((operand[0].shape[0], weight[0].shape[1]), dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        operand, weight, out, ends, use_psum_layout=True, ensure_zero_padding=False,
        expected_m_for_psum_layout=expected_rows,
    )  # fmt: skip
    return out


def _scales(rows: int, groups: int, packed: bool, device: torch.device) -> torch.Tensor:
    if packed:
        return packed_ue8m0_scales(rows, groups, device)
    return torch.empty((rows, groups), dtype=torch.float32, device=device)


def _swiglu(
    gate_up: torch.Tensor, src: torch.Tensor, experts: FrozenFP8Experts, packed: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = gate_up.shape[0], gate_up.shape[1] // 2
    out = gate_up.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    sf = _scales(rows, width // TILE, packed, gate_up.device)
    _swiglu_kernel[(triton.cdiv(rows, _SWIGLU_ROWS), width // TILE)](
        gate_up, src, out, sf, rows, WIDTH=width, ROWS=_SWIGLU_ROWS, GATE_CAP=experts.gate_softcap,
        UP_CAP=experts.up_softcap, PACKED=packed, num_warps=_SWIGLU_WARPS,
    )  # fmt: skip
    return out, sf.t() if packed else sf


def _swiglu_backward(
    grad: torch.Tensor,
    gate_up: torch.Tensor,
    weights: torch.Tensor,
    src: torch.Tensor,
    experts: FrozenFP8Experts,
    weight_grad: bool,
    packed: bool,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
    rows, width = gate_up.shape[0], gate_up.shape[1] // 2
    out = gate_up.new_empty((rows, 2 * width), dtype=torch.float8_e4m3fn)
    sf = _scales(rows, 2 * width // TILE, packed, gate_up.device)
    dots = gate_up.new_empty(rows, dtype=torch.float32) if weight_grad else weights
    _swiglu_backward_kernel[(triton.cdiv(rows, _SWIGLU_BACKWARD_ROWS),)](
        grad, gate_up, weights, src, out, sf, dots, rows, WIDTH=width, ROWS=_SWIGLU_BACKWARD_ROWS,
        GATE_CAP=experts.gate_softcap, UP_CAP=experts.up_softcap, ROW_DOT=weight_grad, PACKED=packed,
        num_warps=_SWIGLU_BACKWARD_WARPS,
    )  # fmt: skip
    return (out, sf.t() if packed else sf), dots if weight_grad else None


class _FrozenFP8ExpertFFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, sorted_weights, layout: _ExpertRows, experts: FrozenFP8Experts, compute_output: bool):
        ctx.packed = env_flag("HALO_FROZEN_EXPERTS_FP8_PACKED_OPERANDS")
        if ctx.packed:
            tokens_fp8 = cast_token_rows_to_fp8(tokens, layout.token_rows, layout.capacity, REFERENCE_AMAX_FLOOR)
        else:
            tokens_fp8 = cast_rows_to_fp8(tokens, layout.src, tokens.shape[1], REFERENCE_AMAX_FLOOR)
        gate_up = _grouped_gemm(tokens_fp8, experts.gate_up.forward, layout.ends, layout.expected_rows)
        del tokens_fp8
        ctx.save_for_backward(gate_up, layout.ends, layout.src, layout.weights, layout.rows, layout.token_rows)
        ctx.experts, ctx.expected_rows, ctx.weights_dtype = experts, layout.expected_rows, sorted_weights.dtype
        if not compute_output:
            return tokens.new_empty(tokens.shape)
        hidden = _swiglu(gate_up, layout.src, experts, ctx.packed)
        out = _grouped_gemm(hidden, experts.down.forward, layout.ends, layout.expected_rows)
        return gather_reduce_rows(out, layout.token_rows, layout.weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        gate_up, ends, src, weights, rows, token_rows = ctx.saved_tensors
        experts, expected_rows = ctx.experts, ctx.expected_rows
        if ctx.packed:
            grad_fp8 = cast_token_rows_to_fp8(grad_out, token_rows, gate_up.shape[0], GRADIENT_AMAX_FLOOR)
        else:
            grad_fp8 = cast_rows_to_fp8(grad_out, src, grad_out.shape[1], GRADIENT_AMAX_FLOOR)
        grad_hidden = _grouped_gemm(grad_fp8, experts.down.backward, ends, expected_rows)
        del grad_fp8
        grad_gate_up, dots = _swiglu_backward(
            grad_hidden, gate_up, weights, src, experts, ctx.needs_input_grad[1], ctx.packed
        )
        del grad_hidden
        grad_rows = _grouped_gemm(grad_gate_up, experts.gate_up.backward, ends, expected_rows)
        grad_tokens = gather_reduce_rows(grad_rows, token_rows).to(grad_out.dtype)
        grad_weights = None if dots is None else dots.index_select(0, rows).to(ctx.weights_dtype)
        return grad_tokens, grad_weights, None, None, None


def frozen_fp8_expert_ffn(
    tokens: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    offs: torch.Tensor,
    inv_map: torch.Tensor,
    experts: FrozenFP8Experts,
    *,
    compute_output: bool = True,
) -> torch.Tensor:
    """``out[t] = sum_k w * down(swiglu(gate_up(tokens[t])))`` over token ``t``'s routed slots, as the routing sort
    lays them out, on the e4m3 weights, bf16 ``[T, H]``; the gradients reach ``tokens`` and ``sorted_weights``. Without
    ``compute_output`` the down projection and the combine are skipped and the result is uninitialized, for a recompute
    whose backward reads no expert output."""
    layout = _expert_rows(sorted_token_idx, sorted_expert_ids, sorted_weights, offs, inv_map)
    return _FrozenFP8ExpertFFN.apply(tokens, sorted_weights, layout, experts, compute_output)
