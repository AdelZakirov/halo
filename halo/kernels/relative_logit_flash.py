"""The relative-logit attention's forward on FlashAttention 4's SM90 kernel (``third_party/flash_attn_cute``): each warp
stages its rows' relative logits in shared memory a key tile ahead, each query reaches the keys from ``first[b, q]`` to
itself, and the sink joins the softmax normalizer. It writes the output and the base-2 log-sum-exp that the Triton
backward of :mod:`halo.kernels.relative_logit_attention` reads."""

from __future__ import annotations

import functools
import warnings
from types import ModuleType

import torch

from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env

# The band kernel's 128 x 128 tiles over two consumer warpgroups hold a head of this width.
HEAD_DIM = 128
DTYPES = (torch.bfloat16, torch.float16)
# Each query row's logits move in 16-byte chunks.
EXTENT_MULTIPLE = 8
_TILE = 128
_STAGES = 2
_THREADS = 384

# One compiled launch per (dtype, query heads per K/V head, extent).
_compiled: dict[tuple, object] = {}


@functools.cache
def _kernel_modules() -> tuple[ModuleType, ModuleType, ModuleType, ModuleType] | None:
    """The CuTe DSL, the SM90 forward, its tensor conversion and its argument types; ``None`` where the CuTe DSL does
    not import."""
    ensure_fa4_kernel_cache_env()
    try:
        import cutlass.cute as cute  # noqa: PLC0415 — optional CuTe DSL dependency

        from third_party.flash_attn_cute import (  # noqa: PLC0415 — optional CuTe DSL dependency
            cute_dsl_utils,
            flash_fwd_sm90,
            utils,
        )
    except ImportError:
        return None
    return cute, flash_fwd_sm90, cute_dsl_utils, utils


def flash_forward_unsupported(
    dtype: torch.dtype, device: torch.device, head_dim: int, extent: int, padded: bool
) -> str | None:
    """Why the FlashAttention 4 forward cannot run this call, else ``None``."""
    if dtype not in DTYPES:
        return f"FlashAttention 4's band forward takes bf16 or fp16, got {dtype}"
    if head_dim != HEAD_DIM:
        return f"FlashAttention 4's band forward takes a head of {HEAD_DIM}, got {head_dim}"
    if extent % EXTENT_MULTIPLE:
        return f"FlashAttention 4's band forward takes a relative extent divisible by {EXTENT_MULTIPLE}, got {extent}"
    if padded:
        return "FlashAttention 4's band forward reads no padding mask"
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return "FlashAttention 4's band forward runs on SM90"
    if _kernel_modules() is None:
        return (
            "FlashAttention 4's band forward does not import: it needs nvidia-cutlass-dsl and the repository's "
            "third_party package on the import path"
        )
    return None


def _arguments(query, key, value, storage, lse, relative, sinks, first, scale: float) -> list:
    """The forward's arguments in its order: [b, t, h, d] Q/K/V/O views, then no varlen, paging, window, sink, sparsity
    or auxiliary tensors."""
    utils = _kernel_modules()[3]
    query, key, value = (t.transpose(1, 2) for t in (query, key, value))
    return [
        query, key, value, storage, lse, scale, None, None, None, None, None, None, 0, None, None,
        utils.AuxData(None, None), None, None, None, relative, first, sinks,
    ]  # fmt: skip


def _compile(arguments: list, groups: int, extent: int):
    cute, flash_fwd_sm90, cute_dsl_utils, _ = _kernel_modules()
    query = arguments[0]
    kernel = flash_fwd_sm90.FlashAttentionForwardSm90(
        cute_dsl_utils.torch2cute_dtype_map[query.dtype], query.shape[-1], query.shape[-1], groups,
        is_causal=False, is_local=True, pack_gqa=False, tile_m=_TILE, tile_n=_TILE, num_stages=_STAGES,
        num_threads=_THREADS, Q_in_regs=False, intra_wg_overlap=True, mma_pv_is_rs=True, relative_extent=extent,
        lse_log2=True,
    )  # fmt: skip
    converted = [
        cute_dsl_utils.to_cute_tensor(t, assumed_align=16 if t.element_size() == 2 else 4)
        if isinstance(t, torch.Tensor)
        else t
        for t in arguments
    ]
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with warnings.catch_warnings():
        # The auxiliary-data tuple is a compile-time constant the DSL warns it cannot pass at run time.
        warnings.filterwarnings("ignore", message="Argument aux_data", category=UserWarning)
        return cute.compile(kernel, *converted, stream, options="--enable-tvm-ffi")


def flash_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``[batch, tokens, heads, dim]`` output storage and the fp32 ``[batch, heads, tokens]`` base-2 log-sum-exp, sink
    included, for ``query`` ``[batch, heads, tokens, dim]`` and ``key``/``value`` ``[batch, kv_heads, tokens, dim]`` with
    unit last strides, ``relative`` ``[batch, heads, tokens, extent]``, ``sinks`` fp32 ``[batch, heads, tokens]`` and
    ``first`` int32 ``[batch, tokens]``, never decreasing along a row and at most the query's index, both contiguous.
    The first call of a dtype, grouping and extent compiles the kernel."""
    batch, heads, tokens, dim = query.shape
    storage = torch.empty(batch, tokens, heads, dim, dtype=query.dtype, device=query.device)
    lse = torch.empty(batch, heads, tokens, dtype=torch.float32, device=query.device)
    if not tokens:
        return storage, lse
    arguments = _arguments(query, key, value, storage, lse, relative, sinks, first, scale)
    signature = (query.dtype, heads // key.shape[1], relative.shape[-1])
    if signature not in _compiled:
        _compiled[signature] = _compile(arguments, signature[1], signature[2])
    _compiled[signature](*arguments)
    return storage, lse
