"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree on the decoder layers to leave
unchecked across the world, apply that from the next step, and record it in ``output_dir``, whose unfinished plan
limits the next run's."""

from __future__ import annotations

import collections
import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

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
    resolve_unchecked_layers,
)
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


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, every call's checkpointed input and recompute allocation by layer and micro-step (a looped layer makes
    one call per pass), each recompute's time and the peak before the optimizer step. transformers checkpoints a
    layer's ``forward``, inside its module hooks, so only the checkpointed function runs again in the recompute. Early
    stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: StepReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._micro_step = 0
        self._in_backward_recompute = False
        self._inputs: collections.Counter[tuple[int, int]] = collections.Counter()
        self._recomputes: collections.Counter[tuple[int, int]] = collections.Counter()
        self._smallest_recompute: int | None = None
        self._recompute_marks: list[tuple[int, Any, Any]] = []
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recomputes:
            return None
        peak = self._reader.peak()
        layers = range(len(self._checkpoint_funcs))
        micro_steps = range(self._micro_step + 1)
        recompute_us = [0 for _ in layers]
        for index, start, end in self._recompute_marks:
            recompute_us[index] += round(self._reader.seconds_between(start, end) * 1e6)
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            smallest_recompute_bytes=max(self._smallest_recompute or 0, 0),
            layer_extra_bytes=tuple(
                max(self._recomputes[micro, index] - self._inputs[micro, index] for micro in micro_steps)
                for index in layers
            ),
            layer_recompute_us=tuple(recompute_us),
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if self._in_backward_recompute:
                self._micro_step += 1
                self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._inputs[self._micro_step, index] += args[0].nbytes
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start_bytes, start = self._reader.allocated(), self._reader.mark()
        output = function(*args, **kwargs)
        end, allocated = self._reader.mark(), self._reader.allocated() - start_bytes
        self._recomputes[self._micro_step, index] += allocated
        self._smallest_recompute = (
            allocated if self._smallest_recompute is None else min(self._smallest_recompute, allocated)
        )
        self._recompute_marks.append((index, start, end))
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: every reading takes the world MAX, since the prediction grows with the peaks and each
    layer's extra bytes and the budget shrinks with non-torch bytes and the reserved ratio, except the smallest
    recompute, which takes the MIN; the recompute times, from the same reduction, order the layers alike on every rank.
    The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    layers = len(local.layer_extra_bytes)
    reduced = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            -local.smallest_recompute_bytes,
            ratio,
            local.non_torch_bytes,
            *local.layer_extra_bytes,
            *local.layer_recompute_us,
        ]
    )
    peak, head, backward, negated_recompute, world_ratio, non_torch = reduced[:6]
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(
        peak=peak,
        head_phase_peak=head,
        backward_peak=backward,
        smallest_recompute_bytes=-negated_recompute,
        layer_extra_bytes=tuple(reduced[6 : 6 + layers]),
        layer_recompute_us=tuple(reduced[6 + layers :]),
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
    checkpointing the layers the budget holds, only among ``allowed_layers`` when given. The record is written
    unfinished and train end marks it finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        allowed_layers: frozenset[int] | None = None,
        reader: StepReader = CUDA_READER,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.allowed_layers = allowed_layers
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        unchecked, predicted = resolve_unchecked_layers(world, budget, self.allowed_layers)
        self.plan = GradientCheckpointingPlan(unchecked_layers=unchecked, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, unchecked)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            limit = f", limited to {sorted(self.allowed_layers)}" if self.allowed_layers is not None else ""
            saved_us = sum(world.layer_recompute_us[index] for index in unchecked)
            logger.info(
                f"Checkpointing plan at step {state.global_step}: decoder layers {sorted(unchecked)} unchecked of "
                f"{self.context.num_layers}{limit}, saving {saved_us / 1e3:.1f} ms of the measured step's "
                f"{sum(world.layer_recompute_us) / 1e3:.1f} ms of recompute; predicted peak {predicted / gib:.2f} GiB "
                f"allocated against a {budget / gib:.2f} GiB budget (fully checkpointed: peak {world.peak / gib:.2f} "
                f"GiB, reserved {world.reserved_peak / gib:.2f} GiB)."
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
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, limited by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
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
        context, total_device_bytes=total_device_bytes, allowed_layers=allowed_layers
    )
