"""Causal attention with compact relative logits and per-query sinks, in Triton, CUDA only. A score adds
``relative[b, h, q, q - k]`` while ``q - k`` is below the extent; query ``q`` reaches the keys from ``first[b, q]`` to
itself whose ``valid`` flag is set; the sink is one more logit per query with a zero value, folded into the softmax
normalizer. Every pass owns what it writes, so the outputs and gradients are deterministic."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.log import warn_once

logger = logging.getLogger(__name__)

# ``tl.dot`` takes no operand under this many rows or lanes.
MIN_DOT_EXTENT = 16
# The widest head the launch configs' tiles fit in an SM90 block's shared memory.
MAX_HEAD_DIM = 128
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The row count changes per call; specialized, each divisibility class of it would compile a binary. Strides and
# pointers stay specialized: ``_kernel_layout`` hands every launch a 16-aligned layout, which also lets the loads
# vectorize.
_RUNTIME_ARGUMENTS = ["n_tokens"]
_LOG2E = tl.constexpr(1.4426950408889634)
# How a tile every row reaches whole reads the relative logits: none in reach, some past the extent, all within it.
_NO_BIAS = tl.constexpr(0)
_CLIPPED_BIAS = tl.constexpr(1)
_FULL_BIAS = tl.constexpr(2)


class LaunchConfig(NamedTuple):
    rows: int
    keys: int
    warps: int
    stages: int


class PassConfigs(NamedTuple):
    forward: LaunchConfig
    queries: LaunchConfig
    keys: LaunchConfig


# Per SM major, then element size. Tuned on an H200 at Inkling-2-Mini's heads over 8,192 tokens: the forward, the
# query pass and the key pass each took the fastest of about seventeen tile, warp and stage choices. fp32 takes small
# tiles that fit the shared memory; its speed was not tuned.
LAUNCH_CONFIGS = {
    9: {
        2: PassConfigs(LaunchConfig(32, 128, 4, 2), LaunchConfig(64, 32, 4, 3), LaunchConfig(32, 128, 8, 2)),
        4: PassConfigs(LaunchConfig(32, 32, 4, 2), LaunchConfig(32, 32, 4, 2), LaunchConfig(32, 32, 4, 2)),
    },
}

# (dtype, device, heads, K/V heads, head_dim, relative row stride, padding) of every binary compiled or warmed.
_compiled_variants: set[tuple] = set()


def compiled_variants() -> frozenset[tuple]:
    return frozenset(_compiled_variants)


def relative_logit_attention_unsupported(
    dtype: torch.dtype, device: torch.device, head_dim: int, heads: int, kv_heads: int
) -> str | None:
    """Why the kernel cannot run this shape, dtype or device, else ``None``."""
    if device.type != "cuda":
        return f"the relative-logit kernel runs on CUDA, got {device.type}"
    major = torch.cuda.get_device_capability(device)[0]
    if major not in LAUNCH_CONFIGS:
        return f"the relative-logit kernel is tuned for SM {sorted(LAUNCH_CONFIGS)}, got SM{major}x"
    if dtype not in SUPPORTED_DTYPES:
        return f"the relative-logit kernel takes bf16, fp16 or fp32, got {dtype}"
    if not MIN_DOT_EXTENT <= head_dim <= MAX_HEAD_DIM or head_dim & (head_dim - 1):
        return (
            f"the relative-logit kernel needs a power-of-two head_dim from {MIN_DOT_EXTENT} to {MAX_HEAD_DIM}, got "
            f"{head_dim}"
        )
    if kv_heads < 1 or heads % kv_heads:
        return f"{heads} query heads do not group over {kv_heads} K/V heads"
    return None


def launch_configs(dtype: torch.dtype, device: torch.device) -> PassConfigs:
    return LAUNCH_CONFIGS[torch.cuda.get_device_capability(device)[0]][dtype.itemsize]


def last_reaching_queries(first: torch.Tensor) -> torch.Tensor:
    """``last[b, k]``, the last query whose reach ``[first[b, q], q]`` holds key ``k``, for ``first`` int32 ``[batch,
    length]`` never decreasing along a row and at most ``q``; int32, never decreasing."""
    index = torch.arange(first.shape[-1], device=first.device, dtype=first.dtype).expand_as(first).contiguous()
    return (torch.searchsorted(first.contiguous(), index, right=True) - 1).to(torch.int32)


@triton.jit
def _clamp(value, low, high):
    return tl.minimum(tl.maximum(value, low), high)


@triton.jit
def _key_tiles(lo, row_start, row_last, first_last, extent, MASK_ALL, BN: tl.constexpr):
    """Split a query block's key tiles ``[lo, row_last]`` at the bounds of those every row reaches whole: masked tiles
    to ``inner``, then reached tiles with no relative logit, with some, with all, then masked tiles to the end."""
    tiles_end = tl.cdiv(row_last + 1, BN) * BN
    inner = tl.minimum(tl.cdiv(first_last, BN) * BN, tiles_end)
    inner_end = tl.maximum((row_start + 1) // BN * BN, inner)
    if MASK_ALL:
        inner = tiles_end
        inner_end = tiles_end
    no_bias_end = _clamp(tl.maximum(row_start - extent + 1, 0) // BN * BN, inner, inner_end)
    clipped_end = _clamp(tl.cdiv(tl.maximum(row_last - extent + 1, 0), BN) * BN, no_bias_end, inner_end)
    return inner, no_bias_end, clipped_end, inner_end


@triton.jit
def _query_tiles(lo, hi, col_start, col_last, reach_first, extent, MASK_ALL, BM: tl.constexpr):
    """Split a key block's query tiles ``[lo, hi)`` at the bounds of those that reach every key whole: masked tiles
    to ``inner``, then reached tiles with every relative logit, with some, with none, then masked tiles to the end."""
    tiles_end = tl.cdiv(hi, BM) * BM
    inner = _clamp(tl.cdiv(col_last, BM) * BM, lo, tiles_end)
    inner_end = tl.maximum((reach_first + 1) // BM * BM, inner)
    if MASK_ALL:
        inner = tiles_end
        inner_end = tiles_end
    full_end = _clamp((col_start + extent) // BM * BM, inner, inner_end)
    clipped_end = _clamp(tl.cdiv(col_last + extent, BM) * BM, full_end, inner_end)
    return inner, full_end, clipped_end, inner_end


@triton.jit
def _forward_tile(
    q, accumulator, running_max, running_sum, start, rows, row_start, first, k_base, v_base, valid_base, relative_block,
    n_tokens, extent, scale_log2, ks2, vs2,
    D: tl.constexpr, BN: tl.constexpr, RS2: tl.constexpr, MASKED: tl.constexpr, BIAS: tl.constexpr,
    HAS_PADDING: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    # Keys last first, so a row's relative logits run forward through memory.
    cols = start + (BN - 1) - tl.arange(0, BN)
    distance = (rows - start - (BN - 1))[:, None] + tl.arange(0, BN)[None, :]
    relative = relative_block + ((rows - row_start) * RS2)[:, None] + distance
    cols64 = cols.to(tl.int64)
    lanes = tl.arange(0, D)
    if MASKED:
        col_in = cols < n_tokens
        k = tl.load(k_base + cols64[None, :] * ks2 + lanes[:, None], mask=col_in[None, :], other=0.0)
        v = tl.load(v_base + cols64[:, None] * vs2 + lanes[None, :], mask=col_in[:, None], other=0.0)
        keep = (distance >= 0) & (cols[None, :] >= first[:, None])
        if HAS_PADDING:
            keep = keep & (tl.load(valid_base + cols, mask=col_in, other=0) != 0)[None, :]
        bias = tl.load(relative, mask=keep & (distance < extent), other=0.0)
        scores = tl.dot(q, k, input_precision=PRECISION) * scale_log2 + bias.to(tl.float32) * _LOG2E
        scores = tl.where(keep, scores, float("-inf"))
        new_max = tl.maximum(running_max, tl.max(scores, 1))
        shift = tl.where(new_max == float("-inf"), 0.0, new_max)
    else:
        k = tl.load(k_base + cols64[None, :] * ks2 + lanes[:, None])
        v = tl.load(v_base + cols64[:, None] * vs2 + lanes[None, :])
        scores = tl.dot(q, k, input_precision=PRECISION) * scale_log2
        if BIAS == _FULL_BIAS:
            scores += tl.load(relative).to(tl.float32) * _LOG2E
        elif BIAS == _CLIPPED_BIAS:
            scores += tl.load(relative, mask=distance < extent, other=0.0).to(tl.float32) * _LOG2E
        new_max = tl.maximum(running_max, tl.max(scores, 1))
        shift = new_max
    decay = tl.exp2(running_max - shift)
    probs = tl.exp2(scores - shift[:, None])
    running_sum = running_sum * decay + tl.sum(probs, 1)
    accumulator = accumulator * decay[:, None] + tl.dot(probs.to(v.dtype), v, input_precision=PRECISION)
    return accumulator, new_max, running_sum


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _forward_kernel(
    Q, K, V, R, S, FIRST, VALID, OUT, LSE,
    n_tokens, extent, scale_log2,
    qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, rs0, rs1, os0, os1, os2,
    HEADS: tl.constexpr, GROUPS: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RS2: tl.constexpr,
    HAS_PADDING: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    block = tl.program_id(0)
    batch = (tl.program_id(1) // HEADS).to(tl.int64)
    head = (tl.program_id(1) % HEADS).to(tl.int64)
    kv_head = head // GROUPS
    row_start = block * BM
    row_last = tl.minimum(row_start + BM, n_tokens) - 1
    rows = row_start + tl.arange(0, BM)
    row_in = rows < n_tokens
    # Past the end a row repeats the last one: computed, never stored. A block that runs past it is masked whole, so
    # the others keep their rows affine.
    clamped = tl.minimum(rows, row_last)
    rows64 = clamped.to(tl.int64)
    lanes = tl.arange(0, D)
    q = tl.load(Q + batch * qs0 + head * qs1 + rows64[:, None] * qs2 + lanes[None, :])
    first = tl.load(FIRST + batch * n_tokens + clamped)
    k_base = K + batch * ks0 + kv_head * ks1
    v_base = V + batch * vs0 + kv_head * vs1
    valid_base = VALID + batch * n_tokens
    relative_block = R + batch * rs0 + head * rs1 + row_start.to(tl.int64) * RS2
    running_max = tl.full((BM,), float("-inf"), tl.float32)
    running_sum = tl.zeros((BM,), tl.float32)
    accumulator = tl.zeros((BM, D), tl.float32)
    # ``first`` never decreases along a row, so the block's first query reaches furthest back.
    lo = tl.load(FIRST + batch * n_tokens + row_start) // BN * BN
    first_last = tl.load(FIRST + batch * n_tokens + row_last)
    inner, no_bias_end, clipped_end, inner_end = _key_tiles(
        lo, row_start, row_last, first_last, extent, HAS_PADDING or row_start + BM > n_tokens, BN
    )
    for start in range(lo, inner, BN):
        accumulator, running_max, running_sum = _forward_tile(
            q, accumulator, running_max, running_sum, start, clamped, row_start, first, k_base, v_base, valid_base,
            relative_block, n_tokens, extent, scale_log2, ks2, vs2, D, BN, RS2, True, _FULL_BIAS, HAS_PADDING,
            PRECISION,
        )  # fmt: skip
    for start in range(inner, no_bias_end, BN):
        accumulator, running_max, running_sum = _forward_tile(
            q, accumulator, running_max, running_sum, start, rows, row_start, first, k_base, v_base, valid_base,
            relative_block, n_tokens, extent, scale_log2, ks2, vs2, D, BN, RS2, False, _NO_BIAS, HAS_PADDING,
            PRECISION,
        )  # fmt: skip
    for start in range(no_bias_end, clipped_end, BN):
        accumulator, running_max, running_sum = _forward_tile(
            q, accumulator, running_max, running_sum, start, rows, row_start, first, k_base, v_base, valid_base,
            relative_block, n_tokens, extent, scale_log2, ks2, vs2, D, BN, RS2, False, _CLIPPED_BIAS, HAS_PADDING,
            PRECISION,
        )  # fmt: skip
    for start in range(clipped_end, inner_end, BN):
        accumulator, running_max, running_sum = _forward_tile(
            q, accumulator, running_max, running_sum, start, rows, row_start, first, k_base, v_base, valid_base,
            relative_block, n_tokens, extent, scale_log2, ks2, vs2, D, BN, RS2, False, _FULL_BIAS, HAS_PADDING,
            PRECISION,
        )  # fmt: skip
    for start in range(inner_end, row_last + 1, BN):
        accumulator, running_max, running_sum = _forward_tile(
            q, accumulator, running_max, running_sum, start, clamped, row_start, first, k_base, v_base, valid_base,
            relative_block, n_tokens, extent, scale_log2, ks2, vs2, D, BN, RS2, True, _FULL_BIAS, HAS_PADDING,
            PRECISION,
        )  # fmt: skip
    row_stats = (batch * HEADS + head) * n_tokens + clamped
    sink = tl.load(S + row_stats).to(tl.float32) * _LOG2E
    top = tl.maximum(running_max, sink)
    decay = tl.exp2(running_max - top)
    normalizer = running_sum * decay + tl.exp2(sink - top)
    output = accumulator * (decay / normalizer)[:, None]
    tl.store(
        OUT + batch * os0 + head * os1 + rows64[:, None] * os2 + lanes[None, :],
        output.to(OUT.dtype.element_ty),
        mask=row_in[:, None],
    )
    tl.store(LSE + row_stats, top + tl.log2(normalizer), mask=row_in)


@triton.jit
def _query_gradient_tile(
    q, grad_output, grad_query, lse, delta, start, rows, row_start, row_in, first, k_base, v_base, valid_base,
    relative_block, grad_block, n_tokens, extent, scale_log2, ks2, vs2,
    D: tl.constexpr, BN: tl.constexpr, RS2: tl.constexpr, MASKED: tl.constexpr, BIAS: tl.constexpr,
    HAS_PADDING: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    cols = start + (BN - 1) - tl.arange(0, BN)
    distance = (rows - start - (BN - 1))[:, None] + tl.arange(0, BN)[None, :]
    offsets = ((rows - row_start) * RS2)[:, None] + distance
    cols64 = cols.to(tl.int64)
    lanes = tl.arange(0, D)
    if MASKED:
        col_in = cols < n_tokens
        k = tl.load(k_base + cols64[None, :] * ks2 + lanes[:, None], mask=col_in[None, :], other=0.0)
        v = tl.load(v_base + cols64[None, :] * vs2 + lanes[:, None], mask=col_in[None, :], other=0.0)
        keep = (distance >= 0) & (cols[None, :] >= first[:, None])
        if HAS_PADDING:
            keep = keep & (tl.load(valid_base + cols, mask=col_in, other=0) != 0)[None, :]
        bias = tl.load(relative_block + offsets, mask=keep & (distance < extent), other=0.0)
        scores = tl.dot(q, k, input_precision=PRECISION) * scale_log2 + bias.to(tl.float32) * _LOG2E
        scores = tl.where(keep, scores, float("-inf"))
    else:
        k = tl.load(k_base + cols64[None, :] * ks2 + lanes[:, None])
        v = tl.load(v_base + cols64[None, :] * vs2 + lanes[:, None])
        scores = tl.dot(q, k, input_precision=PRECISION) * scale_log2
        if BIAS == _FULL_BIAS:
            scores += tl.load(relative_block + offsets).to(tl.float32) * _LOG2E
        elif BIAS == _CLIPPED_BIAS:
            scores += tl.load(relative_block + offsets, mask=distance < extent, other=0.0).to(tl.float32) * _LOG2E
    probs = tl.exp2(scores - lse[:, None])
    grad_scores = probs * (tl.dot(grad_output, v, input_precision=PRECISION) - delta[:, None])
    grad_query += tl.dot(grad_scores.to(k.dtype), tl.trans(k), input_precision=PRECISION)
    # Each (query, distance) pair is one key: this block alone writes its rows of the relative gradient.
    grad_relative = grad_scores.to(grad_block.dtype.element_ty)
    if MASKED:
        written = (distance >= 0) & (distance < extent) & row_in[:, None] & col_in[None, :]
        tl.store(grad_block + offsets, grad_relative, mask=written)
    elif BIAS == _FULL_BIAS:
        tl.store(grad_block + offsets, grad_relative)
    elif BIAS == _CLIPPED_BIAS:
        tl.store(grad_block + offsets, grad_relative, mask=distance < extent)
    return grad_query


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _query_gradient_kernel(
    Q, K, V, R, S, FIRST, VALID, OUT, DO, LSE, DELTA, DQ, DR, DS,
    n_tokens, extent, scale, scale_log2,
    qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, rs0, rs1, os0, os1, os2, gs0, gs1, gs2,
    HEADS: tl.constexpr, GROUPS: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RS2: tl.constexpr,
    HAS_PADDING: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """dQ, the relative logits' gradient at every distance below the extent, the sinks' gradient, and the ``delta``
    rows the key pass reads."""
    block = tl.program_id(0)
    batch = (tl.program_id(1) // HEADS).to(tl.int64)
    head = (tl.program_id(1) % HEADS).to(tl.int64)
    kv_head = head // GROUPS
    row_start = block * BM
    row_last = tl.minimum(row_start + BM, n_tokens) - 1
    rows = row_start + tl.arange(0, BM)
    row_in = rows < n_tokens
    clamped = tl.minimum(rows, row_last)
    rows64 = clamped.to(tl.int64)
    lanes = tl.arange(0, D)
    q = tl.load(Q + batch * qs0 + head * qs1 + rows64[:, None] * qs2 + lanes[None, :])
    grad_output = tl.load(DO + batch * gs0 + head * gs1 + rows64[:, None] * gs2 + lanes[None, :])
    output = tl.load(OUT + batch * os0 + head * os1 + rows64[:, None] * os2 + lanes[None, :])
    delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), 1)
    row_stats = (batch * HEADS + head) * n_tokens + clamped
    lse = tl.load(LSE + row_stats)
    tl.store(DELTA + row_stats, delta, mask=row_in)
    sink = tl.load(S + row_stats).to(tl.float32) * _LOG2E
    tl.store(DS + row_stats, -tl.exp2(sink - lse) * delta, mask=row_in)
    first = tl.load(FIRST + batch * n_tokens + clamped)
    k_base = K + batch * ks0 + kv_head * ks1
    v_base = V + batch * vs0 + kv_head * vs1
    valid_base = VALID + batch * n_tokens
    block_offset = batch * rs0 + head * rs1 + row_start.to(tl.int64) * RS2
    relative_block = R + block_offset
    grad_block = DR + block_offset
    grad_query = tl.zeros((BM, D), tl.float32)
    lo = tl.load(FIRST + batch * n_tokens + row_start) // BN * BN
    first_last = tl.load(FIRST + batch * n_tokens + row_last)
    inner, no_bias_end, clipped_end, inner_end = _key_tiles(
        lo, row_start, row_last, first_last, extent, HAS_PADDING or row_start + BM > n_tokens, BN
    )
    for start in range(lo, inner, BN):
        grad_query = _query_gradient_tile(
            q, grad_output, grad_query, lse, delta, start, clamped, row_start, row_in, first, k_base, v_base,
            valid_base, relative_block, grad_block, n_tokens, extent, scale_log2, ks2, vs2,
            D, BN, RS2, True, _FULL_BIAS, HAS_PADDING, PRECISION,
        )  # fmt: skip
    for start in range(inner, no_bias_end, BN):
        grad_query = _query_gradient_tile(
            q, grad_output, grad_query, lse, delta, start, rows, row_start, row_in, first, k_base, v_base,
            valid_base, relative_block, grad_block, n_tokens, extent, scale_log2, ks2, vs2,
            D, BN, RS2, False, _NO_BIAS, HAS_PADDING, PRECISION,
        )  # fmt: skip
    for start in range(no_bias_end, clipped_end, BN):
        grad_query = _query_gradient_tile(
            q, grad_output, grad_query, lse, delta, start, rows, row_start, row_in, first, k_base, v_base,
            valid_base, relative_block, grad_block, n_tokens, extent, scale_log2, ks2, vs2,
            D, BN, RS2, False, _CLIPPED_BIAS, HAS_PADDING, PRECISION,
        )  # fmt: skip
    for start in range(clipped_end, inner_end, BN):
        grad_query = _query_gradient_tile(
            q, grad_output, grad_query, lse, delta, start, rows, row_start, row_in, first, k_base, v_base,
            valid_base, relative_block, grad_block, n_tokens, extent, scale_log2, ks2, vs2,
            D, BN, RS2, False, _FULL_BIAS, HAS_PADDING, PRECISION,
        )  # fmt: skip
    for start in range(inner_end, row_last + 1, BN):
        grad_query = _query_gradient_tile(
            q, grad_output, grad_query, lse, delta, start, clamped, row_start, row_in, first, k_base, v_base,
            valid_base, relative_block, grad_block, n_tokens, extent, scale_log2, ks2, vs2,
            D, BN, RS2, True, _FULL_BIAS, HAS_PADDING, PRECISION,
        )  # fmt: skip
    # The distances below the extent no tile reached, keys before ``lo`` or before the sequence, hold zero.
    zero_start = lo - tl.cdiv(tl.maximum(lo - (row_start - extent + 1), 0), BN) * BN
    zeros = tl.zeros((BM, BN), grad_block.dtype.element_ty)
    for start in range(zero_start, lo, BN):
        distance = (clamped - start - (BN - 1))[:, None] + tl.arange(0, BN)[None, :]
        offsets = ((clamped - row_start) * RS2)[:, None] + distance
        tl.store(grad_block + offsets, zeros, mask=row_in[:, None] & (distance < extent))
    tl.store(
        DQ + batch * qs0 + head * qs1 + rows64[:, None] * qs2 + lanes[None, :],
        (grad_query * scale).to(DQ.dtype.element_ty),
        mask=row_in[:, None],
    )


@triton.jit
def _key_gradient_tile(
    k, v, grad_key, grad_value, start, col_start, q_base, do_base, lse_base, delta_base, first_base, relative_base,
    n_tokens, extent, scale_log2, qs2, gs2,
    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RS2: tl.constexpr, MASKED: tl.constexpr, BIAS: tl.constexpr,
    PRECISION: tl.constexpr,
):  # fmt: skip
    """One query tile's share of a key block's dK and dV, laid out keys by queries."""
    rows = start + tl.arange(0, BM)
    lanes = tl.arange(0, D)
    if MASKED:
        row_in = rows < n_tokens
        rows = tl.minimum(rows, n_tokens - 1)
    rows64 = rows.to(tl.int64)
    query_t = tl.load(q_base + rows64[None, :] * qs2 + lanes[:, None])
    grad_output = tl.load(do_base + rows64[:, None] * gs2 + lanes[None, :])
    lse = tl.load(lse_base + rows)
    delta = tl.load(delta_base + rows)
    # Keys last first, so a query's relative logits over the block run forward through memory.
    distance = (rows - col_start - (BN - 1))[None, :] + tl.arange(0, BN)[:, None]
    relative = relative_base + start.to(tl.int64) * RS2 + ((rows - start) * RS2)[None, :] + distance
    scores = tl.dot(k, query_t, input_precision=PRECISION) * scale_log2
    if MASKED:
        cols = col_start + (BN - 1) - tl.arange(0, BN)
        first = tl.load(first_base + rows)
        keep = (distance >= 0) & (cols[:, None] >= first[None, :]) & row_in[None, :]
        bias = tl.load(relative, mask=keep & (distance < extent), other=0.0)
        scores = tl.where(keep, scores + bias.to(tl.float32) * _LOG2E, float("-inf"))
    elif BIAS == _FULL_BIAS:
        scores += tl.load(relative).to(tl.float32) * _LOG2E
    elif BIAS == _CLIPPED_BIAS:
        scores += tl.load(relative, mask=distance < extent, other=0.0).to(tl.float32) * _LOG2E
    probs = tl.exp2(scores - lse[None, :])
    grad_value += tl.dot(probs.to(grad_output.dtype), grad_output, input_precision=PRECISION)
    grad_probs = tl.dot(v, tl.trans(grad_output), input_precision=PRECISION)
    grad_scores = probs * (grad_probs - delta[None, :])
    grad_key += tl.dot(grad_scores.to(query_t.dtype), tl.trans(query_t), input_precision=PRECISION)
    return grad_key, grad_value


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _key_gradient_kernel(
    Q, K, V, R, FIRST, LAST, VALID, DO, LSE, DELTA, DK, DV,
    n_tokens, extent, scale, scale_log2,
    qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, rs0, rs1, gs0, gs1, gs2,
    HEADS: tl.constexpr, GROUPS: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, RS2: tl.constexpr,
    HAS_PADDING: tl.constexpr, PRECISION: tl.constexpr,
):  # fmt: skip
    """dK and dV of one key block, summed over the query heads of its K/V head in one program."""
    block = tl.program_id(0)
    batch = (tl.program_id(1) // (HEADS // GROUPS)).to(tl.int64)
    kv_head = (tl.program_id(1) % (HEADS // GROUPS)).to(tl.int64)
    col_start = block * BN
    col_last = tl.minimum(col_start + BN, n_tokens) - 1
    cols = col_start + (BN - 1) - tl.arange(0, BN)
    col_in = cols < n_tokens
    cols64 = cols.to(tl.int64)
    lanes = tl.arange(0, D)
    k = tl.load(
        K + batch * ks0 + kv_head * ks1 + cols64[:, None] * ks2 + lanes[None, :], mask=col_in[:, None], other=0.0
    )
    v = tl.load(
        V + batch * vs0 + kv_head * vs1 + cols64[:, None] * vs2 + lanes[None, :], mask=col_in[:, None], other=0.0
    )
    # ``last`` never decreases along a row: the block's last key is reached furthest ahead, its first one by every
    # query up to the last that reaches it.
    hi = tl.load(LAST + batch * n_tokens + col_last) + 1
    reach_first = tl.load(LAST + batch * n_tokens + col_start)
    lo = col_start // BM * BM
    inner, full_end, clipped_end, inner_end = _query_tiles(
        lo, hi, col_start, col_last, reach_first, extent, col_start + BN > n_tokens, BM
    )
    first_base = FIRST + batch * n_tokens
    grad_key = tl.zeros((BN, D), tl.float32)
    grad_value = tl.zeros((BN, D), tl.float32)
    for group in range(GROUPS):
        head = kv_head * GROUPS + group
        q_base = Q + batch * qs0 + head * qs1
        do_base = DO + batch * gs0 + head * gs1
        lse_base = LSE + (batch * HEADS + head) * n_tokens
        delta_base = DELTA + (batch * HEADS + head) * n_tokens
        relative_base = R + batch * rs0 + head * rs1
        for start in range(lo, inner, BM):
            grad_key, grad_value = _key_gradient_tile(
                k, v, grad_key, grad_value, start, col_start, q_base, do_base, lse_base, delta_base, first_base,
                relative_base, n_tokens, extent, scale_log2, qs2, gs2, D, BM, BN, RS2, True, _FULL_BIAS, PRECISION,
            )  # fmt: skip
        for start in range(inner, full_end, BM):
            grad_key, grad_value = _key_gradient_tile(
                k, v, grad_key, grad_value, start, col_start, q_base, do_base, lse_base, delta_base, first_base,
                relative_base, n_tokens, extent, scale_log2, qs2, gs2, D, BM, BN, RS2, False, _FULL_BIAS, PRECISION,
            )  # fmt: skip
        for start in range(full_end, clipped_end, BM):
            grad_key, grad_value = _key_gradient_tile(
                k, v, grad_key, grad_value, start, col_start, q_base, do_base, lse_base, delta_base, first_base,
                relative_base, n_tokens, extent, scale_log2, qs2, gs2, D, BM, BN, RS2, False, _CLIPPED_BIAS,
                PRECISION,
            )  # fmt: skip
        for start in range(clipped_end, inner_end, BM):
            grad_key, grad_value = _key_gradient_tile(
                k, v, grad_key, grad_value, start, col_start, q_base, do_base, lse_base, delta_base, first_base,
                relative_base, n_tokens, extent, scale_log2, qs2, gs2, D, BM, BN, RS2, False, _NO_BIAS, PRECISION,
            )  # fmt: skip
        for start in range(inner_end, hi, BM):
            grad_key, grad_value = _key_gradient_tile(
                k, v, grad_key, grad_value, start, col_start, q_base, do_base, lse_base, delta_base, first_base,
                relative_base, n_tokens, extent, scale_log2, qs2, gs2, D, BM, BN, RS2, True, _FULL_BIAS, PRECISION,
            )  # fmt: skip
    if HAS_PADDING:
        # No query reaches a padding key: its share above came off scores the forward never summed.
        valid = tl.load(VALID + batch * n_tokens + cols, mask=col_in, other=0) != 0
        grad_key = tl.where(valid[:, None], grad_key, 0.0)
        grad_value = tl.where(valid[:, None], grad_value, 0.0)
    tl.store(
        DK + batch * ks0 + kv_head * ks1 + cols64[:, None] * ks2 + lanes[None, :],
        (grad_key * scale).to(DK.dtype.element_ty),
        mask=col_in[:, None],
    )
    tl.store(
        DV + batch * vs0 + kv_head * vs1 + cols64[:, None] * vs2 + lanes[None, :],
        grad_value.to(DV.dtype.element_ty),
        mask=col_in[:, None],
    )


def _require_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    valid: torch.Tensor | None,
) -> None:
    batch, heads, tokens, dim = query.shape
    if key.shape != value.shape or key.ndim != 4 or key.shape[0] != batch or key.shape[2:] != (tokens, dim):
        raise ValueError(
            f"relative_logit_attention takes query [batch, heads, tokens, dim] and key/value [batch, kv_heads, tokens, "
            f"dim], got {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    if relative.ndim != 4 or relative.shape[:3] != (batch, heads, tokens) or sinks.shape != (batch, heads, tokens, 1):
        raise ValueError(
            f"relative_logit_attention takes relative [batch, heads, tokens, extent] and sinks [batch, heads, tokens, "
            f"1] for {(batch, heads, tokens)}, got {tuple(relative.shape)} and {tuple(sinks.shape)}"
        )
    if not query.dtype == key.dtype == value.dtype == relative.dtype:
        raise ValueError(
            f"relative_logit_attention takes one dtype for Q/K/V and the relative logits, got {query.dtype}, "
            f"{key.dtype}, {value.dtype}, {relative.dtype}"
        )
    for name, bound in (("first", first), ("last", last), ("valid", valid)):
        if bound is not None and (bound.shape != (batch, tokens) or bound.dtype != torch.int32):
            raise ValueError(
                f"relative_logit_attention takes {name} as int32 [batch, tokens] = {(batch, tokens)}, got "
                f"{bound.dtype} {tuple(bound.shape)}"
            )
    reason = relative_logit_attention_unsupported(query.dtype, query.device, dim, heads, key.shape[1])
    if reason is not None:
        raise ValueError(reason)


def _kernel_layout(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``, or a contiguous copy where its pointer or a stride is off the 16-element alignment Triton
    specializes on, which would compile a second binary."""
    aligned = tensor.stride(-1) == 1 and all(stride % MIN_DOT_EXTENT == 0 for stride in tensor.stride()[:-1])
    if aligned and tensor.data_ptr() % (MIN_DOT_EXTENT * tensor.element_size()) == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def variant_key(
    dtype: torch.dtype,
    device: torch.device,
    heads: int,
    kv_heads: int,
    head_dim: int,
    relative_row_stride: int,
    has_padding: bool,
) -> tuple:
    return dtype, device, heads, kv_heads, head_dim, relative_row_stride, has_padding


def _note_variant(variant: tuple, peers_wait: bool) -> None:
    # Halo warms at load only with peers to stall: on one rank every variant compiles at its first launch.
    if not peers_wait:
        _compiled_variants.add(variant)
        return
    warn_once(
        logger,
        _compiled_variants,
        variant,
        "relative_logit_attention compiles variant %s, which load-time warm-up did not cover; this rank compiles it "
        "now and stalls its peers at the next collective.",
        variant,
    )


def _precision(dtype: torch.dtype) -> str:
    return "ieee" if dtype == torch.float32 else "tf32"


class _RelativeLogitAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, relative, sinks, first, last, valid, scale, peers_wait):
        batch, heads, tokens, dim = query.shape
        kv_heads = key.shape[1]
        query, key, value, relative = (_kernel_layout(t) for t in (query, key, value, relative))
        # A fresh fp32 [batch, heads, tokens] buffer whatever the layer hands over, so no sinks dtype or offset compiles
        # a binary of its own; the kernels read it in fp32 anyway.
        sinks_dtype = sinks.dtype
        sinks = sinks.reshape(batch, heads, tokens).to(torch.float32, memory_format=torch.contiguous_format, copy=True)
        first, last = first.contiguous(), last.contiguous()
        has_padding = valid is not None
        valid_arg = valid.contiguous() if has_padding else first
        # [batch, tokens, heads, dim] storage, as the layer's output reshape reads it.
        output = torch.empty(batch, tokens, heads, dim, dtype=query.dtype, device=query.device).transpose(1, 2)
        lse = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
        configs = launch_configs(query.dtype, query.device)
        _note_variant(
            variant_key(query.dtype, query.device, heads, kv_heads, dim, relative.stride(2), has_padding), peers_wait
        )
        if tokens:
            config = configs.forward
            _forward_kernel[(triton.cdiv(tokens, config.rows), batch * heads)](
                query, key, value, relative, sinks, first, valid_arg, output, lse,
                tokens, relative.shape[-1], scale * _LOG2E.value,
                *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *relative.stride()[:2],
                *output.stride()[:3],
                HEADS=heads, GROUPS=heads // kv_heads, D=dim, BM=config.rows, BN=config.keys, RS2=relative.stride(2),
                HAS_PADDING=has_padding, PRECISION=_precision(query.dtype),
                num_warps=config.warps, num_stages=config.stages,
            )  # fmt: skip
        ctx.save_for_backward(query, key, value, relative, sinks, first, last, valid_arg, output, lse)
        ctx.scale, ctx.has_padding, ctx.sinks_dtype = scale, has_padding, sinks_dtype
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, relative, sinks, first, last, valid, output, lse = ctx.saved_tensors
        batch, heads, tokens, dim = query.shape
        kv_heads = key.shape[1]
        grad_output = _kernel_layout(grad_output)
        grad_query = torch.empty_like(query)
        grad_key = torch.empty_like(key)
        grad_value = torch.empty_like(value)
        grad_relative = torch.empty_like(relative)
        grad_sinks = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
        delta = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
        configs = launch_configs(query.dtype, query.device)
        constants = {
            "HEADS": heads, "GROUPS": heads // kv_heads, "D": dim, "RS2": relative.stride(2),
            "HAS_PADDING": ctx.has_padding, "PRECISION": _precision(query.dtype),
        }  # fmt: skip
        if tokens:
            config = configs.queries
            _query_gradient_kernel[(triton.cdiv(tokens, config.rows), batch * heads)](
                query, key, value, relative, sinks, first, valid, output, grad_output, lse, delta,
                grad_query, grad_relative, grad_sinks,
                tokens, relative.shape[-1], ctx.scale, ctx.scale * _LOG2E.value,
                *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *relative.stride()[:2],
                *output.stride()[:3], *grad_output.stride()[:3],
                BM=config.rows, BN=config.keys, num_warps=config.warps, num_stages=config.stages, **constants,
            )  # fmt: skip
            config = configs.keys
            _key_gradient_kernel[(triton.cdiv(tokens, config.keys), batch * kv_heads)](
                query, key, value, relative, first, last, valid, grad_output, lse, delta, grad_key, grad_value,
                tokens, relative.shape[-1], ctx.scale, ctx.scale * _LOG2E.value,
                *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *relative.stride()[:2],
                *grad_output.stride()[:3],
                BM=config.rows, BN=config.keys, num_warps=config.warps, num_stages=config.stages, **constants,
            )  # fmt: skip
        grad_sinks = grad_sinks.to(ctx.sinks_dtype).unsqueeze(-1)
        return grad_query, grad_key, grad_value, grad_relative, grad_sinks, None, None, None, None, None


def relative_logit_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    valid: torch.Tensor | None,
    scale: float,
    *,
    peers_wait: bool = True,
) -> torch.Tensor:
    """``[batch, heads, tokens, dim]`` output, a view of ``[batch, tokens, heads, dim]`` storage, for ``query`` of that
    shape, ``key``/``value`` ``[batch, kv_heads, tokens, dim]``, ``relative`` ``[batch, heads, tokens, extent]`` and
    ``sinks`` ``[batch, heads, tokens, 1]``. ``first`` and ``last`` (:func:`last_reaching_queries`) bound each query's
    reach and each key's readers; ``valid`` flags the keys that are not padding, ``None`` where none is.
    ``peers_wait`` says whether other ranks stall on a compile this rank starts, so a layout no warm-up compiled warns.
    Raises ``ValueError`` where :func:`relative_logit_attention_unsupported` gives a reason."""
    _require_inputs(query, key, value, relative, sinks, first, last, valid)
    return _RelativeLogitAttention.apply(query, key, value, relative, sinks, first, last, valid, scale, peers_wait)


def warm_relative_logit_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    extent: int,
    relative_row_stride: int,
) -> None:
    """Compile the forward and both backward passes for this layout, with and without padding. ``relative_row_stride``
    is the stride between the relative logits of consecutive tokens, ``heads * extent`` in the ``[batch, tokens, heads,
    extent]`` storage the layers emit. Rank-local; the caller fences it."""
    reason = relative_logit_attention_unsupported(dtype, device, head_dim, heads, kv_heads)
    if reason is not None:
        raise ValueError(reason)
    if relative_row_stride not in (extent, heads * extent):
        raise ValueError(
            f"the relative logits of a token sit {relative_row_stride} elements apart, neither {extent} "
            f"([batch, heads, tokens, extent]) nor {heads * extent} ([batch, tokens, heads, extent])"
        )
    length = 2 * extent + 3
    first = torch.zeros(1, length, dtype=torch.int32, device=device)
    last = last_reaching_queries(first)
    for valid in (None, torch.ones(1, length, dtype=torch.int32, device=device)):
        query, key, value = (
            torch.zeros(1, length, h, head_dim, dtype=dtype, device=device).transpose(1, 2).requires_grad_()
            for h in (heads, kv_heads, kv_heads)
        )
        storage = (1, length, heads, extent) if relative_row_stride == heads * extent else (1, heads, length, extent)
        relative = torch.zeros(storage, dtype=dtype, device=device)
        relative = (relative.transpose(1, 2) if relative_row_stride == heads * extent else relative).requires_grad_()
        sinks = torch.zeros(1, heads, length, 1, dtype=dtype, device=device, requires_grad=True)
        _compiled_variants.add(
            variant_key(dtype, device, heads, kv_heads, head_dim, relative_row_stride, valid is not None)
        )
        out = relative_logit_attention(query, key, value, relative, sinks, first, last, valid, 1.0)
        out.backward(torch.zeros_like(out))
    torch.cuda.synchronize(device)
