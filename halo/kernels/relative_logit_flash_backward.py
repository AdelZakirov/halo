"""The relative-logit attention's backward on FlashAttention 4's SM100 kernel, for rows of one document without padding:
a ``score_mod`` adds ``relative[b, h, q, q - k]`` while ``q - k`` is below the extent, its backward writes that logit's
gradient, and the sinks' gradient comes from the output and base-2 log-sum-exp of the whole softmax the forward wrote.
dQ sums in an order of FlashAttention's own unless torch's deterministic algorithms are on. Under
``HALO_RELATIVE_LOGIT_UNFILLED_GRADIENT`` a row of whole tiles writes every logit gradient a key reaches, so only the
first extent queries' slots are zeroed first."""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import ModuleType

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env

HEAD_DIM = 128
DTYPES = (torch.bfloat16, torch.float16)
_LOG2E = tl.constexpr(1.4426950408889634)
_SINK_ROWS = 64
# A row of a multiple of this many tokens leaves no tile row past its end, whose index FlashAttention wraps onto a real
# row: a 2-CTA cluster's keys.
WHOLE_TILE_TOKENS = 256


@functools.cache
def _kernel_modules() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType] | None:
    """The CuTe DSL, its ``cute`` namespace, FlashAttention 4's interface and its utilities; ``None`` where the CuTe DSL
    does not import."""
    ensure_fa4_kernel_cache_env()
    try:
        import cutlass  # noqa: PLC0415 — optional CuTe DSL dependency
        import cutlass.cute as cute  # noqa: PLC0415 — optional CuTe DSL dependency
        from flash_attn.cute import interface, utils  # noqa: PLC0415 — optional CuTe DSL dependency
    except ImportError:
        return None
    return cutlass, cute, interface, utils


def flash_backward_unsupported(dtype: torch.dtype, device: torch.device, head_dim: int, padded: bool) -> str | None:
    """Why the FlashAttention 4 backward cannot run this call, else ``None``."""
    if dtype not in DTYPES:
        return f"FlashAttention 4's relative-logit backward takes bf16 or fp16, got {dtype}"
    if head_dim != HEAD_DIM:
        return f"FlashAttention 4's relative-logit backward takes a head of {HEAD_DIM}, got {head_dim}"
    if padded:
        return "FlashAttention 4's relative-logit backward reads no padding mask"
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 10:
        return "FlashAttention 4's relative-logit backward runs on SM100"
    if _kernel_modules() is None:
        return "FlashAttention 4 does not import"
    return None


def uses_unfilled_relative_gradient() -> bool:
    return env_flag("HALO_RELATIVE_LOGIT_UNFILLED_GRADIENT")


@functools.cache
def _score_mods(extent: int, within_extent: bool, whole_tiles: bool) -> tuple[Callable, Callable]:
    """The ``score_mod`` and its backward for one extent, a constant of both. ``within_extent`` says every key a query
    reaches lies within the extent, so the bias needs no zero past it; a branch there ran the backward up to 1.7 times
    slower on one B300, so neither form branches on the distance. ``whole_tiles`` says no tile row lies past the row's
    end, so every reached logit's gradient is written, a zero too."""
    cutlass, cute, _, utils = _kernel_modules()

    if within_extent:

        @cute.jit
        def relative_logit(score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            distance = cutlass.min(cutlass.max(q_idx[0] - kv_idx[0], 0), extent - 1)
            bias = cutlass.Float32(aux_tensors[0][batch_idx[0], head_idx[0], q_idx[0], distance])
            return score + utils.scalar_to_ssa(bias, cutlass.Float32).broadcast_to((1,))

    else:

        @cute.jit
        def relative_logit(score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            raw = q_idx[0] - kv_idx[0]
            distance = cutlass.min(cutlass.max(raw, 0), extent - 1)
            # One within the extent, zero past it: the sign bit of ``extent - 1 - raw``.
            inside = cutlass.Int32(1) + ((cutlass.Int32(extent - 1) - raw) >> 31)
            bias = cutlass.Float32(aux_tensors[0][batch_idx[0], head_idx[0], q_idx[0], distance])
            return score + utils.scalar_to_ssa(bias * cutlass.Float32(inside), cutlass.Float32).broadcast_to((1,))

    if whole_tiles:

        @cute.jit
        def relative_logit_gradient(grad, score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            distance = q_idx[0] - kv_idx[0]
            if (distance >= 0) & (distance < extent):
                grad_relative = aux_tensors[1]
                grad_relative[batch_idx[0], head_idx[0], q_idx[0], distance] = grad_relative.element_type(grad[0])
            return grad

    else:

        @cute.jit
        def relative_logit_gradient(grad, score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
            # FlashAttention wraps the indices of a tile's rows past the end onto real rows, where their zero gradient
            # would overwrite a real one: a zero is never written, as the buffer starts zeroed.
            distance = q_idx[0] - kv_idx[0]
            if (distance >= 0) & (distance < extent) & (grad[0] != 0):
                grad_relative = aux_tensors[1]
                grad_relative[batch_idx[0], head_idx[0], q_idx[0], distance] = grad_relative.element_type(grad[0])
            return grad

    return relative_logit, relative_logit_gradient


@triton.jit(do_not_specialize=["n_tokens"])
def _sink_gradient_kernel(
    OUT, DO, LSE, S, DS,
    n_tokens,
    os0, os1, os2, gs0, gs1, gs2,
    HEADS: tl.constexpr, D: tl.constexpr, BR: tl.constexpr,
):  # fmt: skip
    """Each query row's sink gradient, ``-exp(sink - lse) * rowsum(dO * O)``."""
    batch = (tl.program_id(1) // HEADS).to(tl.int64)
    head = (tl.program_id(1) % HEADS).to(tl.int64)
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    row_in = rows < n_tokens
    rows64 = rows.to(tl.int64)
    lanes = tl.arange(0, D)
    keep = row_in[:, None]
    output = tl.load(OUT + batch * os0 + head * os1 + rows64[:, None] * os2 + lanes[None, :], mask=keep, other=0.0)
    grad_output = tl.load(DO + batch * gs0 + head * gs1 + rows64[:, None] * gs2 + lanes[None, :], mask=keep, other=0.0)
    delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), 1)
    row_stats = (batch * HEADS + head) * n_tokens + rows64
    lse = tl.load(LSE + row_stats, mask=row_in, other=0.0)
    sink = tl.load(S + row_stats, mask=row_in, other=0.0) * _LOG2E
    tl.store(DS + row_stats, -tl.exp2(sink - lse) * delta, mask=row_in)


def flash_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    sinks: torch.Tensor,
    output: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    scale: float,
    window: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """dQ, dK, dV, the relative logits' gradient and the sinks' fp32 ``[batch, heads, tokens]`` gradient of causal
    attention over the keys fewer than ``window`` tokens before each query, every earlier key where ``window`` is None,
    given the whole softmax's ``output`` and base-2 ``lse``. Takes ``[batch, heads, tokens, dim]`` query, key, value,
    output and output gradient, ``relative`` ``[batch, heads, tokens, extent]`` and ``sinks`` fp32 ``[batch, heads,
    tokens]``; the gradients come back in the same views."""
    batch, heads, tokens, dim = query.shape
    extent = relative.shape[-1]
    if not tokens:
        empty = torch.empty(batch, heads, 0, dtype=torch.float32, device=query.device)
        return (
            torch.empty_like(query),
            torch.empty_like(key),
            torch.empty_like(value),
            torch.empty_like(relative),
            empty,
        )
    # FlashAttention reads [batch, tokens, heads, dim] with the heads dense, the layout the layers hold.
    query_rows, key_rows, value_rows, output_rows, grad_rows = (
        t.transpose(1, 2).contiguous() for t in (query, key, value, output, grad_output)
    )
    grad_query, grad_key, grad_value = (torch.empty_like(t) for t in (query_rows, key_rows, value_rows))
    # Every distance below ``window`` and the extent is reached once no tile row lies past the row's end, so only the
    # first ``extent`` queries, whose slots reach back past the row's start, need their row zeroed: a row no longer
    # than the extent saves nothing.
    whole_tiles = (
        tokens > extent
        and tokens % WHOLE_TILE_TOKENS == 0
        and (window is None or window >= extent)
        and uses_unfilled_relative_gradient()
    )
    if whole_tiles:
        grad_relative = torch.empty_like(relative)
        grad_relative[:, :, :extent].zero_()
    else:
        grad_relative = torch.zeros_like(relative)
    relative_logit, relative_logit_gradient = _score_mods(extent, window is not None and window <= extent, whole_tiles)
    _kernel_modules()[2]._flash_attn_bwd(
        query_rows, key_rows, value_rows, output_rows, grad_rows, lse / _LOG2E.value, softmax_scale=scale, causal=True,
        window_size_left=None if window is None else window - 1, window_size_right=None if window is None else 0,
        deterministic=torch.are_deterministic_algorithms_enabled(), dq=grad_query, dk=grad_key, dv=grad_value,
        score_mod=relative_logit, score_mod_bwd=relative_logit_gradient, aux_tensors=[relative, grad_relative],
    )  # fmt: skip
    grad_sinks = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
    output_view, grad_view = output_rows.transpose(1, 2), grad_rows.transpose(1, 2)
    _sink_gradient_kernel[(triton.cdiv(tokens, _SINK_ROWS), batch * heads)](
        output_view, grad_view, lse, sinks, grad_sinks, tokens, *output_view.stride()[:3], *grad_view.stride()[:3],
        HEADS=heads, D=dim, BR=_SINK_ROWS,
    )  # fmt: skip
    return grad_query.transpose(1, 2), grad_key.transpose(1, 2), grad_value.transpose(1, 2), grad_relative, grad_sinks
