"""``gradient_checkpointing_plan: auto``: measure a fully checkpointed step, agree on the decoder layers to leave
unchecked across the world, apply that from the next step, and record it in ``output_dir``, whose unfinished plan
limits the next run's. With a packed-expert swap it measures a later step over packed experts too and keeps the faster
plan."""

from __future__ import annotations

import collections
import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any, Protocol

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    allowed_layers_after,
    apply_checkpointing_policy,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    reject_unplannable_run,
    resolve_consumer_recomputes,
    resolve_unchecked_layers,
)
from halo.models.recomputed_inputs import consumer_recomputes, recomputable_input_bytes
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class StepReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), once per plan the device bytes outside
    the allocator, and marks on the device's timeline that ``seconds_between`` resolves once the step is done."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    mark: Callable[[], Any]
    seconds_between: Callable[[Any, Any], float]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


def _cuda_mark() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _cuda_seconds_between(start: torch.cuda.Event, end: torch.cuda.Event) -> float:
    end.synchronize()
    return start.elapsed_time(end) / 1e3


CUDA_READER = StepReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
    _cuda_mark,
    _cuda_seconds_between,
)


class ExpertStorageSwap(Protocol):
    """Trades a live model's frozen bf16 experts for packed banks that decode to them, and back."""

    def reject_model_without_adapters(self, model) -> None: ...

    def pack(self, model) -> None: ...

    def unpack(self) -> None: ...


@dataclass(frozen=True)
class _MeasuredPlan:
    """A measured step's plan and its predictions: the peak, and the step time, the measured one less the recompute
    its unchecked layers save."""

    world: StepMemory
    budget: int
    unchecked: tuple[int, ...]
    predicted_peak: int
    measured_seconds: float
    saved_us: int

    @property
    def predicted_seconds(self) -> float:
        return self.measured_seconds - self.saved_us / 1e6


@dataclass
class _CheckpointedCall:
    """One checkpointed call of a micro-step: its layer, its checkpointed input, the inputs its checkpoint saves as
    their recompute, its forward segment's peak and, from the backward, its recompute allocation, its backward
    segment's peak and the bytes its recompute's consumers took as a recompute."""

    layer: int
    input_bytes: int
    recomputable_input_bytes: int
    forward_peak: int = 0
    recompute_bytes: int = 0
    backward_peak: int = 0
    consumer_recompute_bytes: int = 0

    @property
    def extra_bytes(self) -> int:
        return self.recompute_bytes - self.input_bytes + self.recomputable_input_bytes


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs. Each forward call is recorded in order and opens its
    forward segment; each backward recompute is matched to its micro-step's last unmatched call of its layer (a looped
    layer makes one call per pass) and opens that call's backward segment. A segment runs to the next call or
    recompute, or to the backward's end. The allocator peak is read and reset at every boundary, so the step's peak
    stat ends covering its optimizer phase alone. transformers checkpoints a layer's ``forward``, inside its module
    hooks, so only the checkpointed function runs again in the recompute. Early stop is off for the step, so a
    non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: StepReader):
        self._reader = reader
        self._step_peak = 0
        self._reserved_peak = 0
        self._outside_peak = 0
        self._micro_steps: list[list[_CheckpointedCall]] = [[]]
        self._unmatched: collections.defaultdict[int, list[int]] = collections.defaultdict(list)
        self._open: _CheckpointedCall | None = None
        self._in_backward_recompute = False
        self._unmatched_recompute: str | None = None
        self._recompute_marks: list[tuple[int, Any, Any]] = []
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()
        self._step_start = reader.mark()

    def mark_backward_end(self) -> None:
        """Close the backward's last segment, before the optimizer step allocates its own."""
        self._close_phase()

    def step_seconds(self) -> float:
        """The step's time on the device so far, from the probe's start; waits for the device."""
        return self._reader.seconds_between(self._step_start, self._reader.mark())

    def close(self) -> StepMemory | str:
        """Restore the checkpoint functions; the step's reading, or why it has none: no layer recomputed (nothing
        checkpointed), a recompute matched no forward call, or the micro-steps made different checkpointed calls."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute_marks:
            return "no checkpointed layer recomputed in the measured step"
        if self._unmatched_recompute is not None:
            return self._unmatched_recompute
        # Without the backward-end mark the last backward segment runs on through the optimizer phase.
        self._close_phase()
        layers = [call.layer for call in self._micro_steps[0]]
        if any([call.layer for call in calls] != layers for calls in self._micro_steps):
            return (
                "the measured step's micro-steps made different sequences of checkpointed decoder-layer calls "
                f"({[[call.layer for call in calls] for calls in self._micro_steps]}), so no call position prices them"
            )
        positions = list(zip(*self._micro_steps, strict=True))
        recompute_us = [0 for _ in self._checkpoint_funcs]
        for index, start, end in self._recompute_marks:
            recompute_us[index] += round(self._reader.seconds_between(start, end) * 1e6)
        return StepMemory(
            peak=self._step_peak,
            outside_peak=self._outside_peak,
            call_layers=tuple(layers),
            call_extra_bytes=tuple(max(call.extra_bytes for call in calls) for calls in positions),
            # Not below 0: the checkpointed input this subtracts stands for the recomputed output, which a segment
            # peaking after its layer's backward no longer holds.
            call_segment_bytes=tuple(
                max(max(max(call.extra_bytes, 0) - call.recompute_bytes, 0) for call in calls) for calls in positions
            ),
            call_forward_peaks=tuple(max(call.forward_peak for call in calls) for calls in positions),
            call_backward_peaks=tuple(max(call.backward_peak for call in calls) for calls in positions),
            call_consumer_recompute_bytes=tuple(
                max(call.consumer_recompute_bytes for call in calls) for calls in positions
            ),
            layer_recompute_us=tuple(recompute_us),
            reserved_peak=self._reserved_peak,
            non_torch_bytes=self._reader.non_torch(),
        )

    def _take_peak(self) -> int:
        """The peak since the last boundary, which this one resets; the reserved peak is kept across the resets."""
        peak = self._reader.peak()
        self._reserved_peak = max(self._reserved_peak, self._reader.reserved_peak())
        self._reader.reset_peak()
        self._step_peak = max(self._step_peak, peak)
        return peak

    def _close_phase(self) -> None:
        """End the open segment, or the phase outside every segment: before the step's first call, after the
        backward."""
        peak = self._take_peak()
        if self._open is None:
            self._outside_peak = max(self._outside_peak, peak)
        elif self._in_backward_recompute:
            self._open.backward_peak = max(self._open.backward_peak, peak)
        else:
            self._open.forward_peak = max(self._open.forward_peak, peak)
        self._open = None

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        self._close_phase()
        if not in_backward_pass():
            if self._in_backward_recompute:
                self._micro_steps.append([])
                self._unmatched.clear()
                self._in_backward_recompute = False
            calls = self._micro_steps[-1]
            self._unmatched[index].append(len(calls))
            self._open = _CheckpointedCall(
                index,
                args[0].nbytes if args and isinstance(args[0], torch.Tensor) else 0,
                sum(recomputable_input_bytes(arg) for arg in args if isinstance(arg, torch.Tensor)),
            )
            calls.append(self._open)
            return function(*args, **kwargs)
        self._in_backward_recompute = True
        if not self._unmatched[index]:
            # Reported by close(): a rank raising inside its backward alone would strand its peers.
            self._unmatched_recompute = (
                f"the measured step recomputed decoder layer {index} more often than its forward called it"
            )
            return function(*args, **kwargs)
        call = self._micro_steps[-1][self._unmatched[index].pop()]
        start_bytes, start = self._reader.allocated(), self._reader.mark()
        held_bytes = consumer_recomputes.held_bytes
        output = function(*args, **kwargs)
        end, allocated = self._reader.mark(), self._reader.allocated() - start_bytes
        call.recompute_bytes += allocated
        call.consumer_recompute_bytes += consumer_recomputes.held_bytes - held_bytes
        self._open = call
        self._recompute_marks.append((index, start, end))
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, two all-reduces: the first checks that every rank made as many checkpointed calls, so the call
    readings line up position by position, and raises on every rank when they do not. In the second every reading
    takes the world MAX, since the prediction grows with the peaks and each call's bytes and the budget shrinks with
    non-torch bytes and the reserved ratio; the recompute times, from the same reduction, order the layers alike on
    every rank. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    calls = len(local.call_layers)
    most, negated_fewest = rank_max([calls, -calls])
    if most != -negated_fewest:
        raise RuntimeError(
            f"The ranks' measured steps made from {-negated_fewest} to {most} checkpointed decoder-layer calls, so "
            f"their readings do not line up call by call. {PLAN_OFF_REMEDY}."
        )
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    reduced = rank_max(
        [
            local.peak,
            local.outside_peak,
            ratio,
            local.non_torch_bytes,
            *local.call_extra_bytes,
            *local.call_segment_bytes,
            *local.call_forward_peaks,
            *local.call_backward_peaks,
            *local.call_consumer_recompute_bytes,
            *local.layer_recompute_us,
        ]
    )
    peak, outside, world_ratio, non_torch = reduced[:4]
    extra, own, forward, backward, consumer = (reduced[4 + part * calls : 4 + (part + 1) * calls] for part in range(5))
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(
        peak=peak,
        outside_peak=outside,
        call_layers=local.call_layers,
        call_extra_bytes=tuple(extra),
        call_segment_bytes=tuple(own),
        call_forward_peaks=tuple(forward),
        call_backward_peaks=tuple(backward),
        call_consumer_recompute_bytes=tuple(consumer),
        layer_recompute_us=tuple(reduced[4 + 5 * calls :]),
        reserved_peak=reserved,
        non_torch_bytes=non_torch,
    )


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no limit)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no limit here."
            )
        return None
    plan = GradientCheckpointingPlan(**raw)
    return replace(plan, unchecked_layers=tuple(plan.unchecked_layers))


def restore_allowed_layers(output_dir: str, fingerprint: dict, num_layers: int) -> frozenset[int] | None:
    """COLLECTIVE: the layers a previous run's record lets this run leave unchecked, None for no limit. Each rank reads
    its own node's copy and the world keeps the layers every limiting copy allows; an unreadable copy raises on every
    rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its limit)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    allowed = guard.run(lambda: allowed_layers_after(record, fingerprint, num_layers))
    guard.reject()
    # One reduce: whether any rank is limited (MAX), and whether every rank allows each layer (MIN, negated).
    limited, *negated_allowed = rank_max(
        [int(allowed is not None), *(-int(allowed is None or index in allowed) for index in range(num_layers))]
    )
    world = frozenset(index for index, value in enumerate(negated_allowed) if value == -1) if limited else None
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world is not None:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run leaves unchecked at most the decoder layers {sorted(world)}, "
                f"its plan less the last layer it took. Delete the file on every node to plan without that limit."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no limit here.")
    return world


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    uniform_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``uniform_rows`` and ``multimodal_rows`` as its rows and collator make
    them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        uniform_rows=uniform_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to limit this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and, from the next step on, stop
    checkpointing the layers the budget holds, only among ``allowed_layers`` when given. With ``packed_experts``, a
    plan that leaves a layer checkpointed packs the experts and measures the second step after instead, and the faster
    of the two plans applies. The record is written unfinished and train end marks it finished, so the next run knows
    whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        allowed_layers: frozenset[int] | None = None,
        reader: StepReader = CUDA_READER,
        packed_experts: ExpertStorageSwap | None = None,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.allowed_layers = allowed_layers
        self.reader = reader
        self.packed_experts = packed_experts
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._measure_step = MEASURE_STEP
        self._probe: StepMemoryProbe | None = None
        # The plan over bf16 experts, while a later step measures them packed.
        self._unpacked: _MeasuredPlan | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.packed_experts is not None:
            self.packed_experts.reject_model_without_adapters(model)

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == self._measure_step:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        measured_seconds = probe.step_seconds()
        reading = probe.close()
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(reading if isinstance(reading, str) else None, "The checkpointing plan's measurement")
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        unchecked, predicted_peak = resolve_unchecked_layers(world, budget, self.allowed_layers)
        saved_us = sum(world.layer_recompute_us[index] for index in unchecked)
        measured = _MeasuredPlan(world, budget, unchecked, predicted_peak, measured_seconds, saved_us)
        if self.packed_experts is not None:
            room = self.context.num_layers if self.allowed_layers is None else len(self.allowed_layers)
            if self._unpacked is None and len(unchecked) < room:
                # Packed experts free memory for more unchecked layers. The step after the pack allocates again every
                # segment the pack returned to the device, so the one after it is measured.
                self._unpacked = measured
                self.packed_experts.pack(model)
                self._measure_step = self._steps_begun + 2
                return
            if self._unpacked is not None:
                measured = self._apply_faster_expert_storage(measured)
        self._apply_plan(measured, args, state, model)

    def _apply_faster_expert_storage(self, packed: _MeasuredPlan) -> _MeasuredPlan:
        """Keep the experts packed when their plan predicts the faster step, else unpack them; that storage's plan."""
        unpacked = self._unpacked
        keep_packed = packed.predicted_seconds < unpacked.predicted_seconds
        if not keep_packed:
            self.packed_experts.unpack()
        if is_global_main_process():
            logger.info(
                f"Checkpointing plan: packed experts leave layers {sorted(packed.unchecked)} unchecked, a predicted "
                f"{packed.predicted_seconds * 1e3:.1f} ms step, and bf16 experts {sorted(unpacked.unchecked)}, "
                f"{unpacked.predicted_seconds * 1e3:.1f} ms; the experts stay {'packed' if keep_packed else 'bf16'}."
            )
        return packed if keep_packed else unpacked

    def _apply_plan(self, measured: _MeasuredPlan, args, state, model) -> None:
        world, budget, unchecked = measured.world, measured.budget, measured.unchecked
        self.plan = GradientCheckpointingPlan(unchecked_layers=unchecked, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, unchecked)
        # From the world reading, so every rank turns them off alike.
        keeps_consumer_recomputes, predicted_peak = resolve_consumer_recomputes(
            world, budget, unchecked, self.allowed_layers
        )
        consumer_recomputes.enabled = keeps_consumer_recomputes
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            limit = f", limited to {sorted(self.allowed_layers)}" if self.allowed_layers is not None else ""
            consumers = "" if keeps_consumer_recomputes else ", with consumer recomputes off, since it fits them held"
            logger.info(
                f"Checkpointing plan at step {state.global_step}: decoder layers {sorted(unchecked)} unchecked of "
                f"{self.context.num_layers}{limit}{consumers}, saving {measured.saved_us / 1e3:.1f} ms of the "
                f"measured step's {sum(world.layer_recompute_us) / 1e3:.1f} ms of recompute; predicted peak "
                f"{predicted_peak / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    uniform_rows: bool,
    multimodal_rows: bool,
    packed_experts: ExpertStorageSwap | None = None,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, limited by the record in ``output_dir`` and budgeted on the world's smallest device,
    and with ``packed_experts`` also measuring a step over packed experts where the bf16 plan leaves a layer
    checkpointed. Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when
    fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        uniform_rows=uniform_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    allowed_layers = restore_allowed_layers(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(
        context, total_device_bytes=total_device_bytes, allowed_layers=allowed_layers, packed_experts=packed_experts
    )
