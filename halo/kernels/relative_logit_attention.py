"""Causal attention with compact relative logits and per-query sinks, in Triton, CUDA only. A score adds
``relative[b, h, q, q - k]`` while ``q - k`` is below the extent; query ``q`` reaches the keys from ``first[b, q]`` to
itself whose ``valid`` flag is set; the sink is one more logit per query with a zero value, folded into the softmax
normalizer. Every pass owns what it writes, so the outputs and gradients are deterministic; the backward of far keys
on FlashAttention 3 (Hopper) or 4 (Blackwell) is so only under torch's deterministic algorithms."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels import relative_logit_flash, relative_logit_flash_backward
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.log import warn_once

logger = logging.getLogger(__name__)

# ``tl.dot`` takes no operand under this many rows or lanes.
MIN_DOT_EXTENT = 16
# The widest head the launch configs' tiles fit in an SM90 block's shared memory.
MAX_HEAD_DIM = 128
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
FAR_KEY_DTYPES = (torch.bfloat16, torch.float16)
# The row count changes per call; specialized, each divisibility class of it would compile a binary. Strides and
# pointers stay specialized: ``_kernel_layout`` hands every launch a 16-aligned layout, which also lets the loads
# vectorize.
_RUNTIME_ARGUMENTS = ["n_tokens"]
_LOG2E = tl.constexpr(1.4426950408889634)
# Rows per program of the far-key merge.
_MERGE_ROWS = 32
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


# Per SM major, then element size. Tuned at Inkling-2-Mini's heads over 8,192 tokens, on an H200 and a B300: the
# forward, the query pass and the key pass each took the fastest of the tile, warp and stage choices that fit the
# shared memory. fp32 takes small tiles that fit the shared memory; its speed was not tuned.
LAUNCH_CONFIGS = {
    9: {
        2: PassConfigs(LaunchConfig(32, 128, 4, 2), LaunchConfig(64, 32, 4, 3), LaunchConfig(32, 128, 8, 2)),
        4: PassConfigs(LaunchConfig(32, 32, 4, 2), LaunchConfig(32, 32, 4, 2), LaunchConfig(32, 32, 4, 2)),
    },
    10: {
        2: PassConfigs(LaunchConfig(32, 128, 4, 2), LaunchConfig(64, 32, 4, 2), LaunchConfig(64, 32, 4, 2)),
        4: PassConfigs(LaunchConfig(32, 32, 4, 2), LaunchConfig(32, 32, 4, 2), LaunchConfig(32, 32, 4, 2)),
    },
}

# The entry a replay slot holds: a forward's [batch, tokens, heads, dim] output storage and its log-sum-exp.
_REPLAY_ENTRY = "relative_logit_attention"

# (dtype, device, heads, K/V heads, head_dim, relative row stride, padding, far keys, FlashAttention 4 forward,
# FlashAttention 4 backward) of each binary built or warmed.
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


@functools.cache
def _flash_attention_3() -> ModuleType | None:
    """FlashAttention 3's interface, ``None`` where it does not import: it ships on the Hopper image alone."""
    try:
        import flash_attn_interface  # noqa: PLC0415 — optional, Hopper-only dependency
    except ImportError:
        return None
    return flash_attn_interface


@functools.cache
def _flash_attention_4() -> ModuleType | None:
    """FlashAttention 4's interface, ``None`` where the CuTe DSL does not import."""
    ensure_fa4_kernel_cache_env()
    try:
        from flash_attn.cute import interface  # noqa: PLC0415 — optional CuTe DSL dependency
    except ImportError:
        return None
    return interface


def _fa3_far_forward(query, key, value, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    out, lse, *_ = _flash_attention_3()._flash_attn_forward(query, key, value, softmax_scale=scale, causal=True)
    return out, lse


def _fa4_far_forward(query, key, value, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    # Nothing requires a gradient inside the autograd function, so FA4 writes the log-sum-exp only when asked.
    out, lse, *_ = _flash_attention_4()._flash_attn_fwd(
        query, key, value, softmax_scale=scale, causal=True, return_lse=True
    )
    return out, lse


def _fa3_far_backward(grad_output, query, key, value, output, lse, grads, scale: float, deterministic: bool) -> None:
    _flash_attention_3()._flash_attn_backward(
        grad_output, query, key, value, output, lse, dq=grads[0], dk=grads[1], dv=grads[2], softmax_scale=scale,
        is_causal=True, deterministic=deterministic,
    )  # fmt: skip


def _fa4_far_backward(grad_output, query, key, value, output, lse, grads, scale: float, deterministic: bool) -> None:
    _flash_attention_4()._flash_attn_bwd(
        query, key, value, output, grad_output, lse, softmax_scale=scale, causal=True, deterministic=deterministic,
        dq=grads[0], dk=grads[1], dv=grads[2],
    )  # fmt: skip


class _FarKeyKernel(NamedTuple):
    """A causal flash kernel for the far keys: ``forward`` returns the ``[batch, tokens, heads, dim]`` output and the
    natural-log ``[batch, heads, tokens]`` log-sum-exp, ``backward`` writes dQ, dK and dV into ``grads``."""

    name: str
    interface: Callable[[], ModuleType | None]
    forward: Callable
    backward: Callable


# Per SM major. The Blackwell image ships FlashAttention 4 and no 3.
_FAR_KEY_KERNELS = {
    9: _FarKeyKernel("FlashAttention 3", _flash_attention_3, _fa3_far_forward, _fa3_far_backward),
    10: _FarKeyKernel("FlashAttention 4", _flash_attention_4, _fa4_far_forward, _fa4_far_backward),
}


def _far_key_kernel(device: torch.device) -> _FarKeyKernel:
    return _FAR_KEY_KERNELS[torch.cuda.get_device_capability(device)[0]]


def far_keys_unsupported(dtype: torch.dtype, device: torch.device, tokens: int, extent: int) -> str | None:
    """Why a ``far_keys`` call cannot run, else ``None``."""
    if tokens <= extent:
        return f"no key of a {tokens}-token row lies {extent} or more tokens before its query"
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] not in _FAR_KEY_KERNELS:
        return f"the far keys run on SM {sorted(_FAR_KEY_KERNELS)}"
    kernel = _far_key_kernel(device)
    if dtype not in FAR_KEY_DTYPES:
        return f"{kernel.name} takes bf16 or fp16, got {dtype}"
    if kernel.interface() is None:
        return f"{kernel.name} does not import"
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


@triton.jit(do_not_specialize=["n_far"])
def _merge_far_keys_kernel(
    OUT, LSE, FAR, FAR_LSE,
    n_far, extent,
    os0, os1, os2, fs0, fs1, fs2,
    HEADS: tl.constexpr, D: tl.constexpr, BR: tl.constexpr,
):  # fmt: skip
    """Folds the far keys' output and natural log-sum-exp into a near output row and its log2 log-sum-exp, in place."""
    batch = (tl.program_id(1) // HEADS).to(tl.int64)
    head = (tl.program_id(1) % HEADS).to(tl.int64)
    rows = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    row_in = rows < n_far
    lanes = tl.arange(0, D)
    near_stats = LSE + (batch * HEADS + head) * (n_far + extent) + extent + rows
    near_lse = tl.load(near_stats, mask=row_in, other=0.0)
    far_lse = tl.load(FAR_LSE + (batch * HEADS + head) * n_far + rows, mask=row_in, other=0.0) * _LOG2E
    top = tl.maximum(near_lse, far_lse)
    near_share = tl.exp2(near_lse - top)
    far_share = tl.exp2(far_lse - top)
    normalizer = near_share + far_share
    near = OUT + batch * os0 + head * os2 + (rows + extent)[:, None] * os1 + lanes[None, :]
    far = FAR + batch * fs0 + head * fs2 + rows[:, None] * fs1 + lanes[None, :]
    near_out = tl.load(near, mask=row_in[:, None], other=0.0).to(tl.float32)
    far_out = tl.load(far, mask=row_in[:, None], other=0.0).to(tl.float32)
    merged = (near_out * near_share[:, None] + far_out * far_share[:, None]) / normalizer[:, None]
    tl.store(near, merged.to(OUT.dtype.element_ty), mask=row_in[:, None])
    tl.store(near_stats, top + tl.log2(normalizer), mask=row_in)


def _require_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    valid: torch.Tensor | None,
    far_keys: bool,
    flash_forward: bool,
    flash_backward: bool,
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
    if reason is None and far_keys:
        reason = far_keys_unsupported(query.dtype, query.device, tokens, relative.shape[-1])
        if reason is None and valid is not None:
            reason = "far_keys takes rows of one document without padding, got a padding mask"
    if reason is None and flash_forward:
        reason = relative_logit_flash.flash_forward_unsupported(
            query.dtype, query.device, dim, relative.shape[-1], valid is not None
        )
    if reason is None and flash_backward:
        reason = relative_logit_flash_backward.flash_backward_unsupported(
            query.dtype, query.device, dim, valid is not None
        )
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
    far_keys: bool = False,
    flash_forward: bool = False,
    flash_backward: bool = False,
) -> tuple:
    return (
        dtype, device, heads, kv_heads, head_dim, relative_row_stride, has_padding, far_keys, flash_forward,
        flash_backward,
    )  # fmt: skip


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


def _require_replayed(storage: torch.Tensor, lse: torch.Tensor, query: torch.Tensor) -> None:
    batch, heads, tokens, dim = query.shape
    if (
        storage.shape != (batch, tokens, heads, dim)
        or lse.shape != (batch, heads, tokens)
        or storage.dtype != query.dtype
        or storage.device != query.device
    ):
        raise RuntimeError(
            f"relative_logit_attention replays an output {tuple(storage.shape)} {storage.dtype} on {storage.device} "
            f"into a call of query {tuple(query.shape)} {query.dtype} on {query.device}: a replay slot's second call "
            "must repeat its first call's inputs, as a checkpoint recompute does. Pass a fresh slot to each call site."
        )


def _run_forward(
    query,
    key,
    value,
    relative,
    sinks,
    first,
    valid_arg,
    scale: float,
    peers_wait: bool,
    has_padding: bool,
    far_keys: bool,
    flash_backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward kernel's ``[batch, tokens, heads, dim]`` output storage, as the layer's output reshape reads it, and
    its ``[batch, heads, tokens]`` fp32 log-sum-exp."""
    batch, heads, tokens, dim = query.shape
    kv_heads = key.shape[1]
    storage = torch.empty(batch, tokens, heads, dim, dtype=query.dtype, device=query.device)
    output = storage.transpose(1, 2)
    lse = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
    configs = launch_configs(query.dtype, query.device)
    _note_variant(
        variant_key(
            query.dtype, query.device, heads, kv_heads, dim, relative.stride(2), has_padding, far_keys,
            flash_backward=flash_backward,
        ),
        peers_wait,
    )  # fmt: skip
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
    return storage, lse


def _far_rows(tensor: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Tokens ``[start, stop)`` of a ``[batch, heads, tokens, dim]`` tensor, laid out ``[batch, tokens, heads, dim]``
    as FlashAttention reads them."""
    return tensor.transpose(1, 2)[:, start:stop]


def _merge_far_keys(storage, lse, query, key, value, extent: int, scale: float) -> None:
    """Folds into the near keys' output ``storage`` and log2 ``lse``, in place, every key ``extent`` or more tokens
    before its query, a causal attention of the queries from ``extent`` on over the keys up to ``tokens - extent``."""
    batch, heads, tokens, dim = query.shape
    far = tokens - extent
    far_out, far_lse = _far_key_kernel(query.device).forward(
        _far_rows(query, extent, tokens), _far_rows(key, 0, far), _far_rows(value, 0, far), scale
    )
    _merge_far_keys_kernel[(triton.cdiv(far, _MERGE_ROWS), batch * heads)](
        storage, lse, far_out, far_lse, far, extent, *storage.stride()[:3], *far_out.stride()[:3],
        HEADS=heads, D=dim, BR=_MERGE_ROWS,
    )  # fmt: skip


def _add_far_key_gradients(
    query, key, value, output, lse, grad_output, grad_query, grad_key, grad_value, extent: int, scale: float
) -> None:
    """Adds the far keys' share of dQ, dK and dV, under the whole softmax's ``output`` and log2 ``lse``. FlashAttention
    3 and 4 reduce dQ in an order of their own unless deterministic algorithms are on."""
    tokens = query.shape[2]
    far = tokens - extent
    far_query, far_key, far_value = _far_rows(query, extent, tokens), _far_rows(key, 0, far), _far_rows(value, 0, far)
    grads = [torch.empty_like(t, memory_format=torch.contiguous_format) for t in (far_query, far_key, far_value)]
    _far_key_kernel(query.device).backward(
        _far_rows(grad_output, extent, tokens), far_query, far_key, far_value, _far_rows(output, extent, tokens),
        (lse[:, :, extent:] / _LOG2E.value).contiguous(), grads, scale, torch.are_deterministic_algorithms_enabled(),
    )  # fmt: skip
    _far_rows(grad_query, extent, tokens).add_(grads[0])
    _far_rows(grad_key, 0, far).add_(grads[1])
    _far_rows(grad_value, 0, far).add_(grads[2])


def _run_backward(
    query, key, value, relative, sinks, first, last, valid, output, lse, grad_output, scale: float, has_padding: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """dQ, dK, dV, the relative logits' gradient and the sinks' fp32 ``[batch, heads, tokens]`` gradient, over the keys
    ``first``/``last`` bound, of a softmax whose normalizer ``lse`` and output ``output`` the call returned."""
    batch, heads, tokens, dim = query.shape
    kv_heads = key.shape[1]
    grad_query = torch.empty_like(query)
    grad_key = torch.empty_like(key)
    grad_value = torch.empty_like(value)
    grad_relative = torch.empty_like(relative)
    grad_sinks = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
    delta = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
    configs = launch_configs(query.dtype, query.device)
    constants = {
        "HEADS": heads, "GROUPS": heads // kv_heads, "D": dim, "RS2": relative.stride(2),
        "HAS_PADDING": has_padding, "PRECISION": _precision(query.dtype),
    }  # fmt: skip
    if tokens:
        config = configs.queries
        _query_gradient_kernel[(triton.cdiv(tokens, config.rows), batch * heads)](
            query, key, value, relative, sinks, first, valid, output, grad_output, lse, delta,
            grad_query, grad_relative, grad_sinks,
            tokens, relative.shape[-1], scale, scale * _LOG2E.value,
            *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *relative.stride()[:2],
            *output.stride()[:3], *grad_output.stride()[:3],
            BM=config.rows, BN=config.keys, num_warps=config.warps, num_stages=config.stages, **constants,
        )  # fmt: skip
        config = configs.keys
        _key_gradient_kernel[(triton.cdiv(tokens, config.keys), batch * kv_heads)](
            query, key, value, relative, first, last, valid, grad_output, lse, delta, grad_key, grad_value,
            tokens, relative.shape[-1], scale, scale * _LOG2E.value,
            *query.stride()[:3], *key.stride()[:3], *value.stride()[:3], *relative.stride()[:2],
            *grad_output.stride()[:3],
            BM=config.rows, BN=config.keys, num_warps=config.warps, num_stages=config.stages, **constants,
        )  # fmt: skip
    return grad_query, grad_key, grad_value, grad_relative, grad_sinks


def _forward_outputs(
    query,
    key,
    value,
    relative,
    sinks,
    first,
    valid_arg,
    scale: float,
    peers_wait: bool,
    has_padding: bool,
    far_keys: bool,
    flash_forward: bool,
    flash_backward: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The output storage and base-2 log-sum-exp of the whole softmax: on FlashAttention 4's kernel under
    ``flash_forward``, else on the Triton kernel with the far keys merged in from FlashAttention 3 or 4."""
    if not flash_forward:
        storage, lse = _run_forward(
            query, key, value, relative, sinks, first, valid_arg, scale, peers_wait, has_padding, far_keys,
            flash_backward,
        )  # fmt: skip
        if far_keys:
            _merge_far_keys(storage, lse, query, key, value, relative.shape[-1], scale)
        return storage, lse
    heads, kv_heads, dim = query.shape[1], key.shape[1], query.shape[-1]
    variant = variant_key(
        query.dtype, query.device, heads, kv_heads, dim, relative.stride(2), has_padding, far_keys, flash_forward,
        flash_backward,
    )  # fmt: skip
    _note_variant(variant, peers_wait)
    # Under far keys ``first`` bounds the backward's near keys; the forward reads the row's one document whole.
    reach = torch.zeros_like(first) if far_keys else first
    return relative_logit_flash.flash_forward(query, key, value, relative, sinks, reach, scale)


def _recomputed_relative(recompute: Callable[[], torch.Tensor], layout: tuple) -> torch.Tensor:
    """The relative logits ``recompute`` makes again for the backward, in the layout the forward read."""
    relative = recompute()
    if (relative.shape, relative.stride(), relative.dtype) != layout or _kernel_layout(relative) is not relative:
        raise RuntimeError(
            f"the relative logits' recompute returned shape {tuple(relative.shape)}, strides {relative.stride()}, "
            f"{relative.dtype} at pointer {relative.data_ptr():#x}, where the forward read {layout}: it must return "
            f"the logits the forward was given, bit for bit and in their layout."
        )
    return relative


class _RelativeLogitAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, query, key, value, relative, sinks, first, last, valid, scale, peers_wait, replay, far_keys, flash_forward,
        flash_backward, window, relative_recompute,
    ):  # fmt: skip
        batch, heads, tokens, _ = query.shape
        query, key, value, laid_out = (_kernel_layout(t) for t in (query, key, value, relative))
        # A copied layout is no longer what the recompute returns, so the copy is held.
        ctx.relative_recompute = relative_recompute if laid_out is relative else None
        relative = laid_out
        # A fresh fp32 [batch, heads, tokens] buffer whatever the layer hands over, so no sinks dtype or offset compiles
        # a binary of its own; the kernels read it in fp32 anyway.
        sinks_dtype = sinks.dtype
        sinks = sinks.reshape(batch, heads, tokens).to(torch.float32, memory_format=torch.contiguous_format, copy=True)
        first, last = first.contiguous(), last.contiguous()
        has_padding = valid is not None
        valid_arg = valid.contiguous() if has_padding else first
        replayed = replay.pop(_REPLAY_ENTRY, None) if replay is not None else None
        if replayed is None:
            storage, lse = _forward_outputs(
                query, key, value, relative, sinks, first, valid_arg, scale, peers_wait, has_padding, far_keys,
                flash_forward, flash_backward,
            )  # fmt: skip
            if replay is not None:
                replay[_REPLAY_ENTRY] = storage, lse
        else:
            storage, lse = replayed
            _require_replayed(storage, lse, query)
        output = storage.transpose(1, 2)
        held_relative = relative if ctx.relative_recompute is None else None
        ctx.save_for_backward(query, key, value, held_relative, sinks, first, last, valid_arg, output, lse)
        ctx.relative_layout = relative.shape, relative.stride(), relative.dtype
        ctx.scale, ctx.has_padding, ctx.sinks_dtype, ctx.far_keys = scale, has_padding, sinks_dtype, far_keys
        ctx.flash_backward, ctx.window = flash_backward, window
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value, relative, sinks, first, last, valid, output, lse = ctx.saved_tensors
        if relative is None:
            relative = _recomputed_relative(ctx.relative_recompute, ctx.relative_layout)
        grad_output = _kernel_layout(grad_output)
        if ctx.flash_backward:
            # With the far keys apart, the score_mod's backward runs over the keys within the extent alone.
            window = relative.shape[-1] if ctx.far_keys else ctx.window
            grads = relative_logit_flash_backward.flash_backward(
                query, key, value, relative, sinks, output, lse, grad_output, ctx.scale, window
            )
        else:
            grads = _run_backward(
                query, key, value, relative, sinks, first, last, valid, output, lse, grad_output, ctx.scale,
                ctx.has_padding,
            )  # fmt: skip
        grad_query, grad_key, grad_value, grad_relative, grad_sinks = grads
        if ctx.far_keys:
            _add_far_key_gradients(
                query, key, value, output, lse, grad_output, grad_query, grad_key, grad_value, relative.shape[-1],
                ctx.scale,
            )  # fmt: skip
        grad_sinks = grad_sinks.to(ctx.sinks_dtype).unsqueeze(-1)
        nones = (None,) * 11
        return grad_query, grad_key, grad_value, grad_relative, grad_sinks, *nones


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
    replay: dict | None = None,
    far_keys: bool = False,
    flash_forward: bool = False,
    flash_backward: bool = False,
    window: int | None = None,
    relative_recompute: Callable[[], torch.Tensor] | None = None,
) -> torch.Tensor:
    """``[batch, heads, tokens, dim]`` output, a view of ``[batch, tokens, heads, dim]`` storage, for ``query`` of that
    shape, ``key``/``value`` ``[batch, kv_heads, tokens, dim]``, ``relative`` ``[batch, heads, tokens, extent]`` and
    ``sinks`` ``[batch, heads, tokens, 1]``. ``first`` and ``last`` (:func:`last_reaching_queries`) bound each query's
    reach and each key's readers; ``valid`` flags the keys that are not padding, ``None`` where none is.
    ``peers_wait`` says whether other ranks stall on a compile this rank starts, so a layout no warm-up compiled warns.
    ``replay`` carries one call's output and log-sum-exp to the next call on the same inputs: a call finding it empty
    runs the forward kernel and fills it, the next takes them back in place of the kernel and empties it, so a
    checkpoint recompute that passes its first pass's slot skips the forward. ``far_keys`` adds to each query every key
    ``extent`` or more tokens before it, on FlashAttention 3 or 4, merged into the softmax by log-sum-exp: ``first`` and
    ``last`` then bound the keys within the extent alone, and each row is one document without padding.
    ``flash_forward`` runs the forward on FlashAttention 4's SM90 kernel, which writes what the Triton backward reads.
    ``flash_backward`` runs the backward on FlashAttention 4's SM100 kernel over the keys fewer than ``window`` tokens
    before each query, every earlier key where ``window`` is None, in place of ``first`` and ``last``, so each row is
    one document without padding; with ``far_keys`` it runs over the keys within the extent.
    ``relative_recompute``, which must return ``relative`` bit for bit from tensors held anyway, is held in the logits'
    place and run at the backward, so the logits are freed after the forward. Raises ``ValueError`` where
    :func:`relative_logit_attention_unsupported`, with ``far_keys`` :func:`far_keys_unsupported`, with
    ``flash_forward`` :func:`relative_logit_flash.flash_forward_unsupported`, or with ``flash_backward``
    :func:`relative_logit_flash_backward.flash_backward_unsupported` gives a reason, and ``RuntimeError`` where
    a replayed output does not fit the call or, at the backward, the recompute returns logits of another layout."""
    _require_inputs(query, key, value, relative, sinks, first, last, valid, far_keys, flash_forward, flash_backward)
    return _RelativeLogitAttention.apply(
        query, key, value, relative, sinks, first, last, valid, scale, peers_wait, replay, far_keys, flash_forward,
        flash_backward, window, relative_recompute,
    )  # fmt: skip


def warm_relative_logit_kernels(
    device: torch.device,
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    extent: int,
    relative_row_stride: int,
    flash_forward: bool = False,
    flash_backward: bool = False,
) -> None:
    """Compile the forward and both backward passes for this layout, with and without padding, and with far keys where
    :func:`far_keys_unsupported` gives no reason; under ``flash_forward`` also FlashAttention 4's forward of the rows
    without padding, and under ``flash_backward`` FlashAttention 4's backward of a full layer and of a sliding one whose
    window is the extent, on long rows and on rows of one tile, and under ``HALO_RELATIVE_LOGIT_UNFILLED_GRADIENT`` on a
    row of whole tiles. ``relative_row_stride`` is the stride between the relative logits of consecutive tokens,
    ``heads * extent`` in the ``[batch, tokens, heads, extent]`` storage the layers emit. Rank-local; the caller fences
    it."""
    reason = relative_logit_attention_unsupported(dtype, device, head_dim, heads, kv_heads)
    if reason is not None:
        raise ValueError(reason)
    if relative_row_stride not in (extent, heads * extent):
        raise ValueError(
            f"the relative logits of a token sit {relative_row_stride} elements apart, neither {extent} "
            f"([batch, heads, tokens, extent]) nor {heads * extent} ([batch, tokens, heads, extent])"
        )
    length = 2 * extent + 3
    whole = torch.zeros(1, length, dtype=torch.int32, device=device)
    # A sliding window of the extent's width, which also bounds the near keys where the far keys run apart.
    near = (torch.arange(length, device=device, dtype=torch.int32) - (extent - 1)).clamp_(min=0).unsqueeze(0)
    # Reach, padding, far keys, flash forward, flash backward, window.
    calls = [
        (whole, None, False, False, False, None),
        (whole, torch.ones(1, length, dtype=torch.int32, device=device), False, False, False, None),
    ]
    far_keys_run = far_keys_unsupported(dtype, device, length, extent) is None
    if far_keys_run:
        calls.append((near, None, True, False, False, None))
    if flash_forward:
        calls += [(first, None, far, True, False, None) for first, valid, far, *_ in calls if valid is None]
    if flash_backward:
        # FlashAttention 4 compiles a row of one 128-token tile apart.
        short = torch.zeros(1, 64, dtype=torch.int32, device=device)
        calls += [
            (first, None, False, False, True, window)
            for first, window in ((whole, None), (near, extent), (short, None), (short, extent))
        ]
        if far_keys_run:
            calls.append((near, None, True, False, True, None))
        if relative_logit_flash_backward.uses_unfilled_relative_gradient():
            # A row of whole tiles writes every slot and compiles a gradient of its own.
            tiles = relative_logit_flash_backward.WHOLE_TILE_TOKENS
            even = triton.cdiv(2 * extent + 3, tiles) * tiles
            even_near = (torch.arange(even, device=device, dtype=torch.int32) - (extent - 1)).clamp_(min=0)[None]
            even_whole = torch.zeros(1, even, dtype=torch.int32, device=device)
            calls += [(even_whole, None, False, False, True, None), (even_near, None, False, False, True, extent)]
            if far_keys_unsupported(dtype, device, even, extent) is None:
                calls.append((even_near, None, True, False, True, None))
    for first, valid, far_keys, flash, backward, window in calls:
        length = first.shape[1]
        query, key, value = (
            torch.zeros(1, length, h, head_dim, dtype=dtype, device=device).transpose(1, 2).requires_grad_()
            for h in (heads, kv_heads, kv_heads)
        )
        storage = (1, length, heads, extent) if relative_row_stride == heads * extent else (1, heads, length, extent)
        relative = torch.zeros(storage, dtype=dtype, device=device)
        relative = (relative.transpose(1, 2) if relative_row_stride == heads * extent else relative).requires_grad_()
        sinks = torch.zeros(1, heads, length, 1, dtype=dtype, device=device, requires_grad=True)
        variant = variant_key(
            dtype, device, heads, kv_heads, head_dim, relative_row_stride, valid is not None, far_keys, flash, backward
        )
        _compiled_variants.add(variant)
        out = relative_logit_attention(
            query, key, value, relative, sinks, first, last_reaching_queries(first), valid, 1.0, far_keys=far_keys,
            flash_forward=flash, flash_backward=backward, window=window,
        )  # fmt: skip
        out.backward(torch.zeros_like(out))
    torch.cuda.synchronize(device)
