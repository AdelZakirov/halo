"""Inkling 2's fp32 glue as compiled kernels under ``HALO_INKLING2_COMPILE``: the small upstream modules and Mini's
message gate compiled as they are, the block and message residuals as fp64 sums rounded once (a Triton kernel on CUDA),
the short convolutions as sums over their taps masked at document starts; the fused layers, norms and SwiGLU kernel as
one kernel each, and a fused layer's recompute without its experts' unread down projection, each under its own switch.
One process: the kernels compile in step one."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Hashable
from types import MappingProxyType

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels import attention_residual
from halo.kernels.rms_norm_cast import rms_norm_cast, supports_rms_norm_cast
from halo.kernels.softcapped_swiglu import find_packed_gate_up, softcapped_swiglu
from halo.models.families.inkling2 import (
    UPSTREAM_DECODER_LAYER_FORWARDS,
    apply_inkling2_patches,
    decoder_layer_forward,
    layer_crossing_taps,
)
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

_compiled_forwards: dict[tuple[type, Hashable], Callable] = {}


def uses_inkling2_compile() -> bool:
    return env_flag("HALO_INKLING2_COMPILE")


def uses_inkling2_fused_layers() -> bool:
    return env_flag("HALO_INKLING2_FUSED_LAYERS")


def uses_inkling2_fused_norms() -> bool:
    return env_flag("HALO_INKLING2_FUSED_NORMS")


def uses_inkling2_swiglu_kernel() -> bool:
    return env_flag("HALO_INKLING2_SWIGLU_KERNEL")


def uses_inkling2_swiglu_routing_gradient() -> bool:
    return env_flag("HALO_INKLING2_SWIGLU_ROUTING_GRADIENT")


def uses_inkling2_skip_unread_expert_output() -> bool:
    return env_flag("HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT")


def uses_inkling2_router_kernel() -> bool:
    return env_flag("HALO_INKLING2_ROUTER_KERNEL")


def uses_inkling2_residual_split_gradients() -> bool:
    return env_flag("HALO_INKLING2_RESIDUAL_SPLIT_GRADIENTS")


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
    if (
        attend is attention_residual.attend_over_blocks
        and 2 <= queries.shape[0] <= attention_residual.SPLIT_GRADIENT_QUERIES
        and uses_inkling2_residual_split_gradients()
    ):
        return attention_residual.attend_over_blocks_per_query(
            block_states, partial_block_states, queries, self.norm.eps
        )
    mixed = attend(block_states, partial_block_states, queries, self.norm.eps)
    # One query's output as a view: unbind's backward would stack its one gradient into a copy.
    return (mixed.squeeze(-2),) if mixed.shape[-2] == 1 else mixed.unbind(-2)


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


def upcast_sum(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """``first + second`` in fp32, each upcast first: a decoder layer's residual after its attention."""
    return first.float() + second.float()


def downcast_sum(residual: torch.Tensor, update: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``residual + update`` at ``dtype``: a decoder layer's output."""
    return (residual + update).to(dtype)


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


def _is_native_weighted_norm(norm) -> bool:
    """Whether ``norm`` runs torch's fused ``F.rms_norm`` with its weight multiplied in fp32, the forward Halo's Liger
    spec installs on Inkling 2's weighted norm."""
    return getattr(norm, "native_rms_casting_mode", None) == "gemma" and getattr(norm, "with_scale", True)


def _reads_no_input_value(convolution) -> bool:
    """Whether the backward of ``convolution``'s call reads no value of its input: its taps frozen and the rows at
    known positions, where its masked sum holds only the taps and the positions."""
    positions = getattr(convolution, "document_positions", None)
    return (
        positions is not None
        and positions.dim() == 2
        and not any(parameter.requires_grad for parameter in convolution.parameters())
    )


def _call_with_output_unread(mlp, hidden_states: torch.Tensor) -> torch.Tensor:
    """``mlp(hidden_states)`` with Halo's EP MoE layer told that the call's output goes unread in a recompute."""
    if not hasattr(type(mlp), "expert_output_unread"):
        raise ValueError(
            f"HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT skips the down projection inside Halo's EP MoE layer, but this "
            f"decoder layer's MLP is a {type(mlp).__name__}. Unset it, or run the experts on Halo's EP layer."
        )
    mlp.expert_output_unread = True
    try:
        return mlp(hidden_states)
    finally:
        mlp.expert_output_unread = False


class _FusedGlue:
    """The compiled glue of a fused decoder layer: the residual sums with their casts, each one kernel around the
    layer's own convolution kernels, and, with ``fuse_norms``, each native weighted norm with its cast as one Triton
    kernel that equals torch's norm bit for bit. With ``skip_unread_expert_output`` the MLP's down projection runs no
    GEMM in a recompute where the convolution after it reads no value of its input."""

    def __init__(self, fuse_norms: bool, skip_unread_expert_output: bool) -> None:
        self.fuse_norms = fuse_norms
        self.skip_unread_expert_output = skip_unread_expert_output
        self.upcast_sum = _compile(upcast_sum)
        self.downcast_sum = _compile(downcast_sum)

    def normed(self, norm, hidden_states: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``norm(hidden_states).to(dtype)``, under ``fuse_norms`` one kernel each way where ``norm`` is the native
        weighted norm and :func:`supports_rms_norm_cast` takes the rows."""
        if self.fuse_norms and _is_native_weighted_norm(norm) and supports_rms_norm_cast(hidden_states, norm.weight):
            return rms_norm_cast(hidden_states, norm.weight, norm.variance_epsilon, dtype)
        return norm(hidden_states).to(dtype)

    @staticmethod
    def shared_normed(norm, hidden_states: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """The query, key and value inputs of one shared norm: upstream norms once and casts three times, so the three
        inputs' gradients reach the norm summed in fp32."""
        normed = norm(hidden_states)
        return tuple(normed.to(dtype) for _ in range(3))

    def tail(self, layer, attention_output, block_residual, block_states, mlp_message, dtype, **convolution_kwargs):
        """Upstream's layer from its attention output on: the post-attention convolution and residual, the block
        state at a boundary, the MLP input and message, the MLP and its convolution added to the residual."""
        convolved = layer.post_attention_convolution(attention_output, **convolution_kwargs)
        if layer.is_block_boundary:
            residual = convolved.float()
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            residual = self.upcast_sum(block_residual, convolved)
        hidden_states = layer.mlp_input(block_states, residual)[0]
        if mlp_message is not None:
            hidden_states = layer.mlp_message_gate(hidden_states, mlp_message)
        hidden_states = self.normed(layer.post_attention_layernorm, hidden_states, dtype)
        convolution = layer.post_mlp_convolution
        if self.skip_unread_expert_output and _reads_no_input_value(convolution):
            hidden_states = _call_with_output_unread(layer.mlp, hidden_states)
        else:
            hidden_states = layer.mlp(hidden_states)
        return self.downcast_sum(residual, convolution(hidden_states, **convolution_kwargs), dtype)


def _sliding_inputs(glue: _FusedGlue, layer, hidden_states, block_states, messages, dtype):
    """Upstream ``SlidingDecoderLayer``'s attention input: the block residual, normed."""
    if layer.attention_input is not None:
        hidden_states = layer.attention_input(block_states, hidden_states)[0]
    return {"hidden_states": glue.normed(layer.input_layernorm, hidden_states, dtype)}, None


def _full_inputs(glue: _FusedGlue, layer, hidden_states, block_states, messages, dtype):
    """Upstream ``FullDecoderLayer``'s attention inputs: the three-query block residual, each normed."""
    if layer.attention_input is None:
        query = key = value = hidden_states
    else:
        query, key, value = layer.attention_input(block_states, hidden_states)
    return {
        "hidden_states": glue.normed(layer.q_input_layernorm, query, dtype),
        "key_hidden_states": glue.normed(layer.k_input_layernorm, key, dtype),
        "value_hidden_states": glue.normed(layer.v_input_layernorm, value, dtype),
    }, None


def _sliding_loop_inputs(glue: _FusedGlue, layer, hidden_states, block_states, messages, dtype):
    """Upstream ``SlidingLoopDecoderLayer``'s attention inputs: the block residual, gated with each message after the
    first pass, normed by the one input norm."""
    hidden_states = layer.attention_input(block_states, hidden_states)[0]
    if messages is None:
        query, key, value = glue.shared_normed(layer.input_layernorm, hidden_states, dtype)
        mlp_message = None
    else:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)
        query = glue.normed(layer.input_layernorm, layer.q_message_gate(hidden_states, query_message), dtype)
        key = glue.normed(layer.input_layernorm, layer.k_message_gate(hidden_states, key_message), dtype)
        value = glue.normed(layer.input_layernorm, layer.v_message_gate(hidden_states, value_message), dtype)
    return {"hidden_states": query, "key_hidden_states": key, "value_hidden_states": value}, mlp_message


def _full_loop_inputs(glue: _FusedGlue, layer, hidden_states, block_states, messages, dtype):
    """Upstream ``FullLoopDecoderLayer``'s attention inputs: the three-query block residual, gated with each message
    after the first pass, each normed."""
    query, key, value = layer.attention_input(block_states, hidden_states)
    mlp_message = None
    if messages is not None:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)
        query = layer.q_message_gate(query, query_message)
        key = layer.k_message_gate(key, key_message)
        value = layer.v_message_gate(value, value_message)
    return {
        "hidden_states": glue.normed(layer.q_input_layernorm, query, dtype),
        "key_hidden_states": glue.normed(layer.k_input_layernorm, key, dtype),
        "value_hidden_states": glue.normed(layer.v_input_layernorm, value, dtype),
    }, mlp_message


def _fused_layer_forward(upstream: Callable, inputs: Callable, glue: _FusedGlue) -> Callable:
    """A pre- or post-loop decoder layer's forward with its residual sums and casts fused into one kernel each; a cache
    or a padding mask runs ``upstream``."""

    @functools.wraps(upstream)
    def forward(
        self, hidden_states, block_states, attention_mask=None, relative_distance=None, conv_mask=None, cache=None,
        **kwargs,
    ):  # fmt: skip
        if cache is not None or conv_mask is not None:
            return upstream(
                self, hidden_states, block_states, attention_mask=attention_mask,
                relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, **kwargs,
            )  # fmt: skip
        dtype = hidden_states.dtype
        states, mlp_message = inputs(glue, self, hidden_states, block_states, None, dtype)
        attention_output, _ = self.self_attn(
            **states, attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask,
            cache=cache, **kwargs,
        )  # fmt: skip
        return glue.tail(
            self, attention_output, hidden_states, block_states, mlp_message, dtype, cache=cache, conv_mask=conv_mask,
            **kwargs,
        )  # fmt: skip

    return forward


def _fused_loop_layer_forward(upstream: Callable, inputs: Callable, glue: _FusedGlue) -> Callable:
    """A looped decoder layer's forward, as :func:`_fused_layer_forward`, with its messages and cache offset."""

    @functools.wraps(upstream)
    def forward(
        self, hidden_states, block_states, messages=None, attention_mask=None, relative_distance=None,
        conv_mask=None, cache=None, cache_offset=0, **kwargs,
    ):  # fmt: skip
        if cache is not None or conv_mask is not None:
            return upstream(
                self, hidden_states, block_states, messages, attention_mask=attention_mask,
                relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, cache_offset=cache_offset,
                **kwargs,
            )  # fmt: skip
        dtype = hidden_states.dtype
        states, mlp_message = inputs(glue, self, hidden_states, block_states, messages, dtype)
        attention_output, _ = self.self_attn(
            **states, attention_mask=attention_mask, relative_distance=relative_distance, conv_mask=conv_mask,
            cache=cache, cache_offset=cache_offset, **kwargs,
        )  # fmt: skip
        return glue.tail(
            self, attention_output, hidden_states, block_states, mlp_message, dtype, cache=cache, conv_mask=conv_mask,
            cache_offset=cache_offset, **kwargs,
        )  # fmt: skip

    return forward


def _softcapped_swiglu_forward(compiled: Callable) -> Callable:
    """The experts' SwiGLU on :func:`softcapped_swiglu` where ``gate`` and ``up`` are the halves of one packed tensor it
    takes, ``compiled`` anywhere else."""

    @functools.wraps(compiled)
    def forward(self, gate, up):
        gate_up = find_packed_gate_up(gate, up)
        if gate_up is None:
            return compiled(self, gate, up)
        return softcapped_swiglu(gate_up, self.gate_softcap.softcap, self.up_softcap.softcap)

    return forward


def _replace_forward(owner: type, build: Callable[[Callable], Callable], variant: Hashable = None) -> None:
    """``owner.forward`` as ``build`` makes it from the forward it first finds, the same object at every call of one
    ``variant``, so the compiled graphs survive a second load."""
    replacement = _compiled_forwards.get((owner, variant))
    if replacement is None:
        replacement = _compiled_forwards[owner, variant] = build(owner.forward)
    if owner.forward is not replacement:
        patch_layer_forward(owner, replacement)


def _patch_fused_layers() -> None:
    """Every decoder layer class's forward fused under ``HALO_INKLING2_FUSED_LAYERS``, wrapped as Halo wraps upstream's."""
    fuse_norms, skip_unread = uses_inkling2_fused_norms(), uses_inkling2_skip_unread_expert_output()
    glue = _FusedGlue(fuse_norms=fuse_norms, skip_unread_expert_output=skip_unread)
    layers = (
        (inkling2_modeling.Inkling2SlidingDecoderLayer, _fused_layer_forward, _sliding_inputs),
        (inkling2_modeling.Inkling2FullDecoderLayer, _fused_layer_forward, _full_inputs),
        (inkling2_loop_modeling.Inkling2LoopSlidingDecoderLayer, _fused_layer_forward, _sliding_inputs),
        (inkling2_loop_modeling.Inkling2LoopFullDecoderLayer, _fused_layer_forward, _full_inputs),
        (inkling2_loop_modeling.Inkling2LoopSlidingLoopDecoderLayer, _fused_loop_layer_forward, _sliding_loop_inputs),
        (inkling2_loop_modeling.Inkling2LoopFullLoopDecoderLayer, _fused_loop_layer_forward, _full_loop_inputs),
    )
    for layer, build, inputs in layers:
        upstream = UPSTREAM_DECODER_LAYER_FORWARDS[layer]
        _replace_forward(
            layer,
            lambda _, upstream=upstream, build=build, inputs=inputs: decoder_layer_forward(
                build(upstream, inputs, glue)
            ),
            variant=(fuse_norms, skip_unread),
        )


def patch_inkling2_compiled_forwards() -> None:
    """With ``HALO_INKLING2_COMPILE`` on, every Inkling 2 and Inkling-2-Mini class whose forward runs fp32 glue takes
    its compiled form, over Halo's own patches, under ``HALO_INKLING2_FUSED_LAYERS`` every decoder layer its fused
    forward, and under ``HALO_INKLING2_SWIGLU_KERNEL`` the experts' SwiGLU its kernel. Idempotent; a no-op with the
    knobs off. Raises in a run of several ranks, whose peers the first step's
    compiles would stall in their next collective, and on a knob without the knob it builds on."""
    if uses_inkling2_swiglu_routing_gradient() and not uses_inkling2_swiglu_kernel():
        raise ValueError(
            "HALO_INKLING2_SWIGLU_ROUTING_GRADIENT takes the routing weights' gradient from the SwiGLU kernel's backward. "
            "Set HALO_INKLING2_SWIGLU_KERNEL=1 with it, or unset it."
        )
    if uses_inkling2_skip_unread_expert_output() and not (
        uses_inkling2_swiglu_routing_gradient() and uses_inkling2_fused_layers()
    ):
        raise ValueError(
            "HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT skips the experts' down projection where a fused decoder layer's "
            "recompute leaves it unread, which holds once the routing weights' gradient comes from the SwiGLU kernel. "
            "Set HALO_INKLING2_SWIGLU_ROUTING_GRADIENT=1 and HALO_INKLING2_FUSED_LAYERS=1 with it, or unset it."
        )
    if uses_inkling2_fused_norms() and not uses_inkling2_fused_layers():
        raise ValueError(
            "HALO_INKLING2_FUSED_NORMS fuses the norms inside the fused decoder layers. Set HALO_INKLING2_FUSED_LAYERS=1 "
            "with it, or unset it."
        )
    if not uses_inkling2_compile():
        if uses_inkling2_fused_layers():
            raise ValueError(
                "HALO_INKLING2_FUSED_LAYERS fuses the decoder layers' compiled glue. Set HALO_INKLING2_COMPILE=1 with "
                "it, or unset it."
            )
        if uses_inkling2_swiglu_kernel():
            raise ValueError(
                "HALO_INKLING2_SWIGLU_KERNEL repeats the compiled SwiGLU's arithmetic, which eager's differs from. Set "
                "HALO_INKLING2_COMPILE=1 with it, or unset it."
            )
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
        if uses_inkling2_swiglu_kernel():
            _replace_forward(getattr(modeling, f"{prefix}SoftcappedSwiGLU"), _softcapped_swiglu_forward, "kernel")
        _replace_forward(
            getattr(modeling, f"{prefix}BlockAttentionResidual"), lambda _: _residual_forward(_block_residual_forward)
        )
        _replace_forward(getattr(modeling, f"{prefix}ShortConvolution"), _masked_short_convolution_forward)
        _replace_forward(getattr(modeling, f"{prefix}DynamicShortConvolution"), _shifted_dynamic_convolution_forward)
    _replace_forward(
        inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
        lambda _: _residual_forward(_message_residual_forward),
    )
    _replace_forward(inkling2_loop_modeling.Inkling2LoopMessageGate, _compile)
    if uses_inkling2_fused_layers():
        _patch_fused_layers()
