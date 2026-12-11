"""The gradient-checkpointing plan: which text decoder layers a run stops checkpointing, chosen from one fully
checkpointed step, the fewest bytes per second of recompute saved first. On the same weights every plan runs the same
forward and loss as full checkpointing; its gradients match bitwise on some models (Qwen3) and only to rounding on others
(Inkling-2-Mini), whose runs then drift apart by rounding."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off and leave HALO_GRADIENT_CHECKPOINTING_PLAN unset (with "
    "gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes and microseconds of one fully checkpointed step. ``head_phase_peak`` is the peak before the first backward
    recompute, ``backward_peak`` before the optimizer step. Per decoder layer, ``layer_extra_bytes`` is what the layer
    holds more through a micro-step once unchecked (every call's recompute allocation less its checkpointed input) and
    ``layer_recompute_us`` the time its recomputes took. ``smallest_recompute_bytes`` is the smallest single recompute
    and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    smallest_recompute_bytes: int
    layer_extra_bytes: tuple[int, ...]
    layer_recompute_us: tuple[int, ...]
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    uniform_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    """``unchecked_layers`` in the order the plan took them, cheapest bytes per second first."""

    unchecked_layers: tuple[int, ...]
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.uniform_rows:
        reasons.append(
            "the collator does not pack the rows and they are not all one length (or not a tokenized map-style "
            "corpus whose lengths can be read), so micro-batches vary in token count and the measured step need not "
            "be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def predict_peak(step: StepMemory, unchecked_layers: Collection[int]) -> int:
    """Each unchecked layer holds its extra bytes through the forward and the backward, and with no layer checkpointed
    the backward loses at least the smallest recompute, whichever ran at its peak; the optimizer phase, after the
    activations are freed, is the same under every plan."""
    extra = sum(max(step.layer_extra_bytes[index], 0) for index in unchecked_layers)
    head_phase = step.head_phase_peak + extra
    all_unchecked = len(set(unchecked_layers)) == len(step.layer_extra_bytes)
    backward = step.backward_peak + extra - (step.smallest_recompute_bytes if all_unchecked else 0)
    return max(head_phase, backward, step.peak)


def relief_order(step: StepMemory) -> list[int]:
    """The decoder layers by the bytes they cost per microsecond of recompute they save, cheapest first: a looped
    layer's every pass counts in both."""
    return sorted(
        range(len(step.layer_extra_bytes)),
        key=lambda index: (max(step.layer_extra_bytes[index], 0) / max(step.layer_recompute_us[index], 1), index),
    )


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_unchecked_layers(
    step: StepMemory, budget_bytes: int, allowed_layers: frozenset[int] | None = None
) -> tuple[tuple[int, ...], int]:
    """The layers to stop checkpointing, taken in :func:`relief_order` while the predicted peak fits, from
    ``allowed_layers`` only when given; with that prediction. A layer that does not fit is passed over, so a cheaper
    one after it can still be taken."""
    chosen: list[int] = []
    for index in relief_order(step):
        if allowed_layers is not None and index not in allowed_layers:
            continue
        if predict_peak(step, [*chosen, index]) <= budget_bytes:
            chosen.append(index)
    return tuple(chosen), predict_peak(step, chosen)


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def allowed_layers_after(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> frozenset[int] | None:
    """The layers a relaunch may leave unchecked after a plan the previous run ended before finishing on (an OOM, a
    crash or a preemption): that plan's, less the last it took, so a plan never replays into the same OOM. None, for no
    limit, without a record for these inputs or after a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return None
    layers = list(record.unchecked_layers)
    if len(set(layers)) != len(layers) or any(not 0 <= index < num_layers for index in layers):
        raise ValueError(
            f"The checkpointing plan record names unchecked_layers={layers}, not distinct indices of the "
            f"{num_layers} decoder layers."
        )
    return frozenset(layers[:-1])


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, unchecked_layers: Collection[int]) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    unchecked = set(unchecked_layers)
    if outside := sorted(index for index in unchecked if not 0 <= index < len(layers)):
        raise ValueError(f"unchecked_layers {outside} are not indices of the {len(layers)} decoder layers.")
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = index not in unchecked
    return len(layers) - len(unchecked)
