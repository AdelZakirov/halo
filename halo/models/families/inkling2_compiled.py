"""Inkling 2's fp32 glue as compiled kernels under ``HALO_INKLING2_COMPILE``: the small upstream modules' forwards and
Mini's message gate compiled as they are, the block and message residuals as fp64 sums rounded once to fp32 (a Triton
kernel on CUDA), and the short convolutions as sums over their taps masked at document starts. One process only: the
kernels compile in the first step."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from types import MappingProxyType

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels import attention_residual
from halo.models.families.inkling2 import apply_inkling2_patches, layer_crossing_taps
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names
from halo.runtime.ranks import get_global_world_size

# ``deterministic`` gives each reduction one fixed config instead of the fastest of several timed at its first launch,
# which sum in different orders. Coalescing analysis fails an assertion on the residuals' dynamic-shape graphs, and a
# mix-order reduction (a residual's backward with trained queries) starts fp64 sums in fp32 accumulators, which Triton
# refuses to compile.
COMPILE_OPTIONS = MappingProxyType(
    {"deterministic": True, "triton.coalesce_tiling_analysis": False, "triton.mix_order_reduction": False}
)
# Upstream modules whose forwards compile unchanged: norms, clips, scales, softcaps, the experts' softcapped SwiGLU and
# the attention output gate.
UPSTREAM_GLUE_CLASSES = (
    "UnweightedRMSNorm",
    "L2Clip",
    "ScaledL2Clip",
    "LogScale",
    "LogScaledL2Clip",
    "GatedOutputProjection",
    "Softcap",
    "SoftcappedSwiGLU",
)
# Graphs per compiled function: a residual compiles one per block count, under no_grad and with grad, and a message
# residual one per looped layer.
RECOMPILE_LIMIT = 64

_compiled_forwards: dict[type, Callable] = {}


def uses_inkling2_compile() -> bool:
    return env_flag("HALO_INKLING2_COMPILE")


def _compile(fn: Callable) -> Callable:
    return torch.compile(fn, dynamic=None, options=dict(COMPILE_OPTIONS))


def attend_over_blocks(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]``: the finished and partial blocks, unweighted-RMS-normed, mixed by each query's softmax
    over the blocks, in fp64 rounded once to fp32. fp64's error lies far below fp32's last place, so the result is the
    exact value rounded, but for a few outputs in tens of millions, in any summation order. Compiled for tensors off
    CUDA, where :func:`attention_residual.attend_over_blocks` runs the same sums. The loop over the blocks keeps their
    count static, so Inductor unrolls both sums: under ``deterministic`` a reduction over a dynamic block count runs one
    program per output, 30 times slower."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).double()
    stacked_states = stacked_states * torch.rsqrt(stacked_states.square().mean(-1, keepdim=True) + eps)
    hidden_size = stacked_states.shape[-1]
    scores = torch.stack([(stacked_states * query).sum(-1) for query in queries.double()], dim=-1)
    weights = (scores * hidden_size**-0.5).softmax(dim=-2)  # [..., blocks, queries]
    blocks = range(stacked_states.shape[-2])
    return sum(weights[..., i, :, None] * stacked_states[..., i, None, :] for i in blocks).float()


def _block_residual_forward(attend: Callable, self, block_states, partial_block_states):
    queries = self.query.view(-1, block_states.shape[-1])
    return attend(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)


def _message_residual_forward(attend: Callable, self, block_states, partial_block_states, loop_layer_idx):
    return attend(block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps)


def _residual_forward(residual_forward: Callable) -> Callable:
    """A residual's forward through :func:`attention_residual.attend_over_blocks` on CUDA and compiled through
    :func:`attend_over_blocks` elsewhere."""
    compiled = _compile(functools.partial(residual_forward, attend_over_blocks))

    def forward(self, block_states, partial_block_states, *args):
        if block_states.is_cuda:
            return residual_forward(
                attention_residual.attend_over_blocks, self, block_states, partial_block_states, *args
            )
        return compiled(self, block_states, partial_block_states, *args)

    return forward


def masked_short_convolution(
    hidden_states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, positions: torch.Tensor
) -> torch.Tensor:
    """The short convolution of ``[B, T, H]`` rows at ``[B, T]`` or ``[1, T]`` positions with ``[K, H]`` taps: output
    t sums ``weight[K - 1 - lag] * x[t - lag]`` over the lags inside its document (``lag <= position``), then adds the
    residual at upstream's scale."""
    kernel_size = weight.shape[0]
    residual = hidden_states.float()
    weight = weight.float()
    out = residual * weight[kernel_size - 1]
    for lag in range(1, kernel_size):
        shifted = F.pad(residual, (0, 0, lag, 0))[:, :-lag]
        out = out + shifted * weight[kernel_size - 1 - lag] * (positions[..., None] >= lag)
    if bias is not None:
        out = out + bias.float()
    return ((out + residual) / math.sqrt(kernel_size + 1)).to(hidden_states.dtype)


def shifted_dynamic_convolution(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """The dynamic short convolution from its projected weights at ``[B, T]`` or ``[1, T]`` positions, each tap a
    shifted copy of the input: a compiled ``unfold`` scatters its backward with atomic adds, which sum in no fixed
    order."""
    batch_size, seq_len, hidden_size = hidden_states.shape
    kernel_size = static_weight.shape[0]
    residual = hidden_states.float()
    heads = residual.view(batch_size, seq_len, num_heads, -1)
    dynamic_weights = dynamic_weights.float().view(batch_size, seq_len, num_heads, 1, kernel_size)
    weights = static_weight.float().T.view(num_heads, -1, kernel_size) + dynamic_weights
    # The tap at lag l reads the token l back, inside this token's document only while l <= its position.
    reach = positions[..., None, None]
    out = heads * weights[..., 0]
    for lag in range(1, kernel_size):
        shifted = F.pad(heads, (0, 0, 0, 0, lag, 0))[:, :-lag]
        out = out + shifted * weights[..., lag] * (reach >= lag)
    out = out.reshape(batch_size, seq_len, hidden_size)
    return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(hidden_states.dtype)


def _document_positions(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """The ``[B, T]`` or ``[1, T]`` positions the masked sums read, ``None`` outside a decoder layer's call. Positions
    Halo's eager convolution refuses raise here too (:func:`layer_crossing_taps`), so the knob accepts no other
    rows."""
    layer_crossing_taps(convolution, hidden_states)
    positions = getattr(convolution, "document_positions", None)
    return positions if positions is not None and positions.dim() == 2 else None


def _mark_widths_static(activations: tuple[torch.Tensor, ...], weights: tuple[torch.Tensor, ...]) -> None:
    """Holds a convolution's widths and taps static in its compiled graph: the last dim of each activation and every
    dim of each weight. One compiled function serves every convolution of its class, at each width the model has
    (Mini's 1,024 and 2,304), and dynamo's automatic dynamic shapes turn a width that changes between calls symbolic:
    indexing by a runtime width runs the kernels three times slower. The token dims stay free to go dynamic."""
    for activation in activations:
        torch._dynamo.mark_static(activation, activation.dim() - 1)
    for weight in weights:
        for dim in range(weight.dim()):
            torch._dynamo.mark_static(weight, dim)


def _masked_short_convolution_forward(halo_forward: Callable) -> Callable:
    """Rows at known positions through :func:`masked_short_convolution`; a cache or a padding mask through
    ``halo_forward``."""
    masked = _compile(masked_short_convolution)

    @takes_legacy_cache_names
    @functools.wraps(halo_forward)
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        positions = None if cache is not None or conv_mask is not None else _document_positions(self, hidden_states)
        if positions is not None:
            # Taps-major, so each tap reads a contiguous row: the kernel reading Conv1d's [H, K] weights with a stride
            # of K takes twice as long at Mini's 2,304 channels.
            weight = self.conv1d.weight.squeeze(1).T.contiguous()
            _mark_widths_static((hidden_states,), (weight,))
            return masked(hidden_states, weight, self.conv1d.bias, positions)
        return halo_forward(
            self, hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )

    return forward


def _shifted_dynamic_convolution_forward(halo_forward: Callable) -> Callable:
    """Rows at known positions through :func:`shifted_dynamic_convolution`; a cache or a padding mask through
    ``halo_forward``."""
    shifted = _compile(shifted_dynamic_convolution)

    @takes_legacy_cache_names
    @functools.wraps(halo_forward)
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        positions = None if cache is not None or conv_mask is not None else _document_positions(self, hidden_states)
        if positions is not None:
            dynamic_weights = self.weight_proj(dynamic_input)
            _mark_widths_static((hidden_states, dynamic_weights), (self.static_weight,))
            return shifted(hidden_states, dynamic_weights, self.static_weight, positions, self.num_heads)
        return halo_forward(
            self, hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )

    return forward


def _replace_forward(owner: type, build: Callable[[Callable], Callable]) -> None:
    """``owner.forward`` as ``build`` makes it from the forward it first finds, the same object at every call, so the
    compiled graphs survive a second load."""
    replacement = _compiled_forwards.get(owner)
    if replacement is None:
        replacement = _compiled_forwards[owner] = build(owner.forward)
    if owner.forward is not replacement:
        patch_layer_forward(owner, replacement)


def patch_inkling2_compiled_forwards() -> None:
    """With ``HALO_INKLING2_COMPILE`` on, every Inkling 2 and Inkling-2-Mini class whose forward runs fp32 glue takes
    its compiled form, over Halo's own patches. Idempotent; a no-op with the knob off. Raises in a run of several ranks,
    whose peers the first step's compiles would stall in their next collective."""
    if not uses_inkling2_compile():
        return
    if get_global_world_size() > 1:
        raise ValueError(
            f"HALO_INKLING2_COMPILE compiles Inkling 2's kernels in the first step, which stalls the other "
            f"{get_global_world_size() - 1} ranks in their next collective. Unset it for a run of more than one rank."
        )
    apply_inkling2_patches()
    # Both settings are dynamo's, read when a frame is traced, with no per-compile form; they reach every compile of the
    # process. A float a module holds (a norm's eps, a softcap) stays a constant of its graph, as in each module's
    # eager forward, where dynamo's default traces it as an input and runs every module of a class through one graph.
    torch._dynamo.config.specialize_float = True
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, RECOMPILE_LIMIT)
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")):
        for name in UPSTREAM_GLUE_CLASSES:
            _replace_forward(getattr(modeling, f"{prefix}{name}"), _compile)
        _replace_forward(
            getattr(modeling, f"{prefix}BlockAttentionResidual"), lambda _: _residual_forward(_block_residual_forward)
        )
        _replace_forward(getattr(modeling, f"{prefix}ShortConvolution"), _masked_short_convolution_forward)
        _replace_forward(getattr(modeling, f"{prefix}DynamicShortConvolution"), _shifted_dynamic_convolution_forward)
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    if message_residual not in _compiled_forwards:
        _compiled_forwards[message_residual] = _residual_forward(_message_residual_forward)
    message_residual.read_messages = _compiled_forwards[message_residual]
    _replace_forward(inkling2_loop_modeling.Inkling2LoopMessageGate, _compile)
