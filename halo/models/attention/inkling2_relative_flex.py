"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on the relative-logit Triton kernel where it
runs (``HALO_RELATIVE_LOGIT_KERNEL``), else on compiled FlexAttention. Both read the relative logits per score at their
compact ``[batch, heads, q_len, rel_extent]`` size, fold the sinks into the softmax normalizer, and take causality, the
sliding window, padding and packed documents from bounds built once per batch and forward. A KV-cache decode step runs
the eager attention."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Literal, NamedTuple, get_args

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag, env_str
from halo.kernels.relative_logit_attention import (
    far_keys_unsupported,
    last_reaching_queries,
    relative_logit_attention,
    relative_logit_attention_unsupported,
    warm_relative_logit_kernels,
)
from halo.kernels.relative_logit_flash import flash_forward_unsupported
from halo.kernels.relative_logit_flash_backward import flash_backward_unsupported
from halo.log import warn_once
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.recomputed_inputs import find_recompute
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"
RelativeLogitKernelMode = Literal["auto", "on", "off"]
_RELATIVE_LOGIT_KERNEL_DEFAULT: RelativeLogitKernelMode = "auto"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
# SM90's tiles: 128-key backward tiles (bit-identical gradients) and a 64x128 forward tile take 27-37% less time than
# the SM100 tiles on a checkpointed call of Inkling-2-Mini's shape on one H200, from 1,024 to 16,384 tokens.
_SM90_KERNEL_OPTIONS = {
    "BLOCK_M": 64,
    "BLOCK_N": 128,
    "BLOCK_M1": 32,
    "BLOCK_N1": 128,
    "BLOCK_M2": 128,
    "BLOCK_N2": 32,
}

# Far keys pay once a row holds more than this many relative extents: at two, Inkling-2-Mini's global call on an H200
# ran 2% slower over a batch of eight rows, at two and a half 2-3% faster.
_FAR_KEYS_MIN_EXTENTS = 2

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so a row is always more than one tile: a shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1
# The batch axis is specialized at 1 too: a batch of one row and a batch of several are two graphs, both warmed.
_WARMUP_BATCHES = (1, 2)

_logged_flex_reasons: set[str] = set()

# Every call has two shape families per attention signature (heads, widths, relative extent and scaling of the layer;
# all inputs requiring grad or none), one row and several, so it compiles four times per signature, a training and a
# forward-only graph of each, all at warm-up. Dynamic, so each micro-batch's length and row count reuse the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _bounds_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[batch, seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    batch, length = first.shape

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=batch, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _per_forward(position_ids: torch.Tensor, key: tuple, padding_mask: torch.Tensor | None, build: Callable):
    """``build()``, kept on ``position_ids`` under ``key`` for the padding mask it was built with."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]
    value = build()
    cache[key] = (padding_mask, value)
    return value


def _batch_block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """The batch's mask over ``max(length, _MIN_ROW_LENGTH)`` tokens a row: a padding token past ``length`` reaches
    itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""

    def build() -> BlockMask:
        first = _first_keys(position_ids, window, batch, length)
        if padding_mask is None:
            valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
        else:
            valid = padding_mask.bool().to(torch.int32)
        if length < _MIN_ROW_LENGTH:
            tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
            first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
            valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
        return _bounds_block_mask(first.contiguous(), valid.contiguous())

    return _per_forward(position_ids, ("block_mask", window, batch, length), padding_mask, build)


def _batch_reach(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The relative-logit kernel's ``first``, ``last`` and ``valid`` bounds of the batch, int32 ``[batch, length]``;
    ``valid`` is None without a padding mask."""

    def build() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        first = _first_keys(position_ids, window, batch, length).to(torch.int32).contiguous()
        valid = None if padding_mask is None else padding_mask.bool().to(torch.int32).contiguous()
        return first, last_reaching_queries(first), valid

    return _per_forward(position_ids, ("reach", window, batch, length), padding_mask, build)


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _sink_epilogue(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """``out`` ``[B, H, Q, D]`` scaled by each query's share ``sigmoid(lse - sink)`` of the softmax mass, returned
    ``[B, Q, H, D]``."""
    share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    return (out.float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()


# One kernel each way where eager passes over the fp32 output six times; ``deterministic`` gives its reduction one fixed
# config instead of the fastest of several timed at the first launch, which sum in different orders.
_compiled_sink_epilogue = torch.compile(_sink_epilogue, dynamic=True, fullgraph=True, options={"deterministic": True})


@functools.cache
def _device_kernel_options(device: torch.device) -> dict[str, int]:
    on_sm90 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9
    return _SM90_KERNEL_OPTIONS if on_sm90 else _KERNEL_OPTIONS


def _detached_leaf(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` cut from its graph, recording a gradient of its own. A view stays a view, of its base detached: the
    compiled graphs guard on an input's base, which ``detach`` drops."""
    if tensor._base is None:
        return tensor.detach().requires_grad_()
    return tensor._base.detach().requires_grad_().as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())


def _replay_slot(module: torch.nn.Module | None) -> dict | None:
    """Inside a gradient-driven checkpoint, the slot that carries the first pass's kernel output to the recompute, so
    the recompute skips the forward kernel; None elsewhere and under ``HALO_RELATIVE_LOGIT_REPLAY=0``. Raises where a
    recompute finds nothing its first pass kept."""
    scope = active_recompute_scope()
    if module is None or scope is None or not scope.grad_enabled or not env_flag("HALO_RELATIVE_LOGIT_REPLAY", True):
        return None
    slot = scope.slot(module, "relative_logit_attention")
    if scope.is_recompute and not slot:
        raise RuntimeError(
            f"{type(module).__name__}: the checkpoint recompute found no attention output from the forward it replays. "
            "HALO_RELATIVE_LOGIT_REPLAY must hold one value for the whole run."
        )
    return slot


def _runs_far_keys(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    query: torch.Tensor,
    extent: int,
    batch: int,
    length: int,
) -> bool:
    """Whether a full-attention call sends the keys past the relative extent to a flash kernel: under
    ``HALO_RELATIVE_LOGIT_FAR_KEYS`` (default on), on rows longer than ``_FAR_KEYS_MIN_EXTENTS`` extents, where
    :func:`far_keys_unsupported` gives no reason, outside a CUDA graph capture unless
    ``HALO_RELATIVE_LOGIT_FAR_KEYS_IN_GRAPHS`` is set, on rows of one document without padding. Reads the positions on
    the host once per forward; a capture reuses a read from before it."""
    if window is not None or padding_mask is not None or length <= _FAR_KEYS_MIN_EXTENTS * extent:
        return False
    if not env_flag("HALO_RELATIVE_LOGIT_FAR_KEYS", True):
        return False
    if far_keys_unsupported(query.dtype, query.device, length, extent):
        return False
    if torch.cuda.is_current_stream_capturing() and not env_flag("HALO_RELATIVE_LOGIT_FAR_KEYS_IN_GRAPHS"):
        return False
    return _restarts(position_ids, batch, length) is False


def _restarts(position_ids: torch.Tensor, batch: int, length: int) -> bool | None:
    """Whether a row of the batch starts a second document past its first token, read on the host once per forward;
    ``None`` inside a CUDA graph capture that finds no read from before it, as the capture refuses one."""
    key = ("restarts", batch, length)
    capturing = position_ids.is_cuda and torch.cuda.is_current_stream_capturing()
    if capturing and key not in getattr(position_ids, _BLOCK_MASKS_ATTR, {}):
        return None
    return _per_forward(position_ids, key, None, lambda: bool(_first_keys(position_ids, None, batch, length).any()))


def resolve_flash_backward(dtype: torch.dtype, device: torch.device, head_dim: int) -> bool:
    """Whether ``HALO_RELATIVE_LOGIT_FLASH_BACKWARD=1`` asks for FlashAttention 4's backward, which then serves each
    call of rows of one document without padding. Raises ``ValueError`` where :func:`flash_backward_unsupported` gives
    a reason for any batch."""
    if not env_flag("HALO_RELATIVE_LOGIT_FLASH_BACKWARD"):
        return False
    reason = flash_backward_unsupported(dtype, device, head_dim, padded=False)
    if reason is not None:
        raise ValueError(
            f"HALO_RELATIVE_LOGIT_FLASH_BACKWARD=1 cannot run: {reason}. Unset it to run the backward on the Triton "
            "kernel."
        )
    return True


def _runs_flash_backward(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, query: torch.Tensor, batch: int, length: int
) -> bool:
    """Whether this call's backward runs on FlashAttention 4: where :func:`resolve_flash_backward` asks for it, on rows
    of one document without padding."""
    if not resolve_flash_backward(query.dtype, query.device, query.shape[-1]):
        return False
    return padding_mask is None and _restarts(position_ids, batch, length) is False


def resolve_flash_forward(dtype: torch.dtype, device: torch.device, head_dim: int, extent: int, padded: bool) -> bool:
    """Whether a kernel call's forward runs on FlashAttention 4's band kernel: under
    ``HALO_RELATIVE_LOGIT_FLASH_FORWARD`` (default off) on a batch without a padding mask, which keeps the Triton
    forward. Raises ``ValueError`` where :func:`flash_forward_unsupported` gives a reason for any batch."""
    if not env_flag("HALO_RELATIVE_LOGIT_FLASH_FORWARD", False):
        return False
    reason = flash_forward_unsupported(dtype, device, head_dim, extent, padded=False)
    if reason is not None:
        raise ValueError(
            f"HALO_RELATIVE_LOGIT_FLASH_FORWARD=1 cannot run: {reason}. Unset it to run the forward on the Triton "
            "kernel."
        )
    return not padded


def relative_logit_kernel_mode() -> RelativeLogitKernelMode:
    mode = env_str("HALO_RELATIVE_LOGIT_KERNEL", _RELATIVE_LOGIT_KERNEL_DEFAULT)
    if mode not in get_args(RelativeLogitKernelMode):
        raise ValueError(f"HALO_RELATIVE_LOGIT_KERNEL={mode!r} is not one of {get_args(RelativeLogitKernelMode)}")
    return mode


def resolve_relative_logit_kernel(
    dtype: torch.dtype, device: torch.device, head_dim: int, heads: int, kv_heads: int
) -> bool:
    """Whether a call runs on the relative-logit kernel rather than FlexAttention: ``HALO_RELATIVE_LOGIT_KERNEL=on``
    raises ``ValueError`` where it cannot, ``auto`` takes FlexAttention for the reason it logs once on rank 0, ``off``
    always takes it."""
    mode = relative_logit_kernel_mode()
    if mode == "off":
        return False
    reason = relative_logit_attention_unsupported(dtype, device, head_dim, heads, kv_heads)
    if reason is None:
        return True
    if mode == "on":
        raise ValueError(
            f"HALO_RELATIVE_LOGIT_KERNEL=on cannot run: {reason}. Set HALO_RELATIVE_LOGIT_KERNEL=auto to fall back to "
            "FlexAttention, or off."
        )
    if is_global_main_process():
        warn_once(logger, _logged_flex_reasons, reason, f"{INKLING2_RELATIVE_FLEX} runs on FlexAttention: %s.", reason)
    return False


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    if resolve_relative_logit_kernel(query.dtype, query.device, query.shape[-1], query.shape[1], key.shape[1]):
        far_keys = _runs_far_keys(position_ids, attention_mask, sliding_window, query, extent, batch, length)
        # With the far keys apart, the kernel reads the near ones, a window of the extent.
        window = extent if far_keys else sliding_window
        first, last, valid = _batch_reach(position_ids, attention_mask, window, batch, length)
        out = relative_logit_attention(
            query,
            key,
            value,
            position_bias,
            sinks,
            first,
            last,
            valid,
            scaling,
            peers_wait=is_multi_rank_run(),
            replay=_replay_slot(module),
            far_keys=far_keys,
            flash_forward=resolve_flash_forward(
                query.dtype, query.device, query.shape[-1], extent, attention_mask is not None
            ),
            flash_backward=_runs_flash_backward(position_ids, attention_mask, query, batch, length),
            window=sliding_window,
            relative_recompute=find_recompute(position_bias),
        )
        return out.transpose(1, 2), None
    block_mask = _batch_block_mask(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value, sinks = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value, sinks))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graphs guard on strides, and the layers hand over transposed views and copies alike.
        query, key, value, sinks = (t.contiguous() for t in (query, key, value, sinks))
    inputs = (query, key, value, position_bias, sinks)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in inputs)
    if records_grad:
        # A frozen input joins as a detached leaf, so neither graph depends on which projections train.
        query, key, value, position_bias, sinks = (t if t.requires_grad else _detached_leaf(t) for t in inputs)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out, aux = _compiled_flex(
            query,
            key,
            value,
            score_mod=_relative_score_mod(position_bias),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=key.shape[1] != query.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options=None if query.dtype == torch.float32 else _device_kernel_options(query.device),
        )
        # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as eager does.
        out = _compiled_sink_epilogue(out, aux.lse, sinks)
    return out[:, :length].contiguous(), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Per attention signature of the model, compile the relative-logit kernel's passes where it serves the call, else
    the block-mask graphs and FlexAttention's and the sink epilogue's training and forward-only graphs of one row and of
    several, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        if resolve_relative_logit_kernel(dtype, device, call.head_dim, call.heads, call.kv_heads):
            # Laid out as the relative-logits patch emits it, [batch, q_len, heads, rel_extent].
            warm_relative_logit_kernels(
                device,
                dtype,
                call.heads,
                call.kv_heads,
                call.head_dim,
                call.extent,
                call.heads * call.extent,
                flash_forward=resolve_flash_forward(dtype, device, call.head_dim, call.extent, padded=False),
                flash_backward=resolve_flash_backward(dtype, device, call.head_dim),
            )
            continue
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for batch in _WARMUP_BATCHES:
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(batch, call.heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    None,
                    call.scaling,
                    # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                    position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=position_ids,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(f"Compiled the {INKLING2_RELATIVE_FLEX} kernels of {len(calls)} call signature(s)")
