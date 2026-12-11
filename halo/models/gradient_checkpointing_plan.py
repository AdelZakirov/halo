"""The gradient-checkpointing plan: which text decoder layers a run stops checkpointing, chosen from one fully
checkpointed step, the fewest bytes per second of recompute saved first. On the same weights every plan runs the same
forward and loss as full checkpointing; its gradients match bitwise on some models (Qwen3) and only to rounding on others
(Inkling-2-Mini), whose runs then drift apart by rounding."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_float
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
# Device share a prediction may fill unless HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION replaces it. Dropless
# EP routing moves the hot rank's receive count from step to step, so an EP group plans with more headroom than its
# measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off and leave HALO_GRADIENT_CHECKPOINTING_PLAN unset (with "
    "gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes and microseconds of one fully checkpointed step. ``outside_peak`` is the peak outside every call's
    segments: before the step's first call and after the backward. Each checkpointed call of a micro-step, in forward
    order, has its decoder layer, ``call_extra_bytes`` (what the call holds more once its layer is unchecked: its
    recompute allocation less its checkpointed input, plus the inputs its checkpoint saved as their recompute),
    ``call_segment_bytes`` (what its own backward segment holds more once unchecked: its extra bytes less its recompute
    allocation, at least 0), ``call_forward_peaks`` (the peak from its start to the next call's; the last call's runs
    through the head and the loss to the first recompute) and ``call_backward_peaks`` (the peak from its recompute's
    start to the next recompute's, or the backward's end; 0 for a call never recomputed), and
    ``call_consumer_recompute_bytes`` (what its recompute's consumers took as a recompute in place of the tensor,
    :mod:`halo.models.recomputed_inputs`, which they hold with consumer recomputes off). ``layer_recompute_us`` is
    each layer's recompute time and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL
    buffers)."""

    peak: int
    outside_peak: int
    call_layers: tuple[int, ...]
    call_extra_bytes: tuple[int, ...]
    call_segment_bytes: tuple[int, ...]
    call_forward_peaks: tuple[int, ...]
    call_backward_peaks: tuple[int, ...]
    call_consumer_recompute_bytes: tuple[int, ...]
    layer_recompute_us: tuple[int, ...]
    reserved_peak: int
    non_torch_bytes: int

    @property
    def layer_extra_bytes(self) -> tuple[int, ...]:
        """Each decoder layer's extra bytes over its calls, a call that frees more than it holds counting none: a looped
        layer holds one activation set per pass."""
        extra = [0] * len(self.layer_recompute_us)
        for layer, call_extra in zip(self.call_layers, self.call_extra_bytes, strict=True):
            extra[layer] += max(call_extra, 0)
        return tuple(extra)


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
    """A call's forward segment holds the extra bytes of the unchecked calls up to and including it. Its backward
    segment holds those of the unchecked calls before it in the forward, whose backward has not run yet, plus its own
    segment bytes once its layer is unchecked: those activations replace the recompute its segment peak already holds.
    Outside the segments no activation is held, the same under every plan."""
    unchecked = set(unchecked_layers)
    peak, held = step.outside_peak, 0
    for layer, extra, own, forward_peak, backward_peak in zip(
        step.call_layers,
        step.call_extra_bytes,
        step.call_segment_bytes,
        step.call_forward_peaks,
        step.call_backward_peaks,
        strict=True,
    ):
        if backward_peak:
            peak = max(peak, backward_peak + held + (own if layer in unchecked else 0))
        if layer in unchecked:
            held += max(extra, 0)
        peak = max(peak, forward_peak + held)
    return peak


def relief_order(step: StepMemory) -> list[int]:
    """The decoder layers by the bytes they cost per microsecond of recompute they save, cheapest first: a looped
    layer's every pass counts in both."""
    extra = step.layer_extra_bytes
    return sorted(range(len(extra)), key=lambda index: (extra[index] / max(step.layer_recompute_us[index], 1), index))


def resolve_budget_fraction(ep_group_size: int) -> float:
    """The device share a prediction may fill: ``HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION`` when set, else
    the dense or EP default. Raises on a value outside ``(0, 1)``."""
    default = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    fraction = env_float("HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION", default)
    if not 0 < fraction < 1:
        raise ValueError(
            f"HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION={fraction} is not a share of the device: set a value "
            f"between 0 and 1, or unset it for the default {default}."
        )
    return fraction


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = resolve_budget_fraction(ep_group_size)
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


def resolve_consumer_recomputes(
    step: StepMemory,
    budget_bytes: int,
    unchecked_layers: Collection[int],
    allowed_layers: frozenset[int] | None = None,
) -> tuple[bool, int]:
    """Whether the run keeps consumer recomputes on, and the plan's predicted peak with that choice. They cost a
    recompute and free memory only for unchecked layers, so they go off when the plan priced with their bytes held,
    in every call and in every backward segment, leaves the same layers unchecked."""
    if not any(step.call_consumer_recompute_bytes):
        return True, predict_peak(step, unchecked_layers)
    held = replace(
        step,
        call_extra_bytes=tuple(
            extra + consumer
            for extra, consumer in zip(step.call_extra_bytes, step.call_consumer_recompute_bytes, strict=True)
        ),
        call_backward_peaks=tuple(
            peak + consumer if peak else 0
            for peak, consumer in zip(step.call_backward_peaks, step.call_consumer_recompute_bytes, strict=True)
        ),
    )
    held_unchecked, held_peak = resolve_unchecked_layers(held, budget_bytes, allowed_layers)
    if set(held_unchecked) == set(unchecked_layers):
        return False, held_peak
    return True, predict_peak(step, unchecked_layers)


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
