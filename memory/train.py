#!/usr/bin/env python
"""Trains the delta-rule memory inside Inkling-2-Mini with Halo, on one GPU. Halo parses the recipe, loads the model
with its Inkling kernels, builds the LoRA adapters and runs its SFT trainer; MemoryTrainer installs the memory after
the adapters, trains it at its own learning rate and computes an episode's losses. The recipe's `dataset` is a JSONL
file of memory.people episodes (`python -m memory.people --split train ...`). Every `eval_every` steps the memory is
scored on eval-split episodes, and the run ends with the adapter, memory.pt and result.json in output_dir (with ema_decay, the weights' moving
average also in <output_dir>-ema; each score before the last saves the weights in <output_dir>-last). A file `stop` put
in output_dir ends the run within 50 steps, scored and saved:
    python -m memory.train memory/recipes/mini-memory.yaml --output_dir=$RUN_DIR/output
On several GPUs memory.replicas starts one such process per GPU.
"""

import json
import logging
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import torch
from transformers import TrainerCallback
from trl import SFTConfig

from halo.checkpoint.parallel.adapters import restore_adapters
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.sources.loading import load_datasets_auto
from halo.entrypoints.data_setup import disable_trl_dataset_prep, load_script_datasets
from halo.entrypoints.model_setup import (
    apply_max_length,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    plan_row_attention,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.body_graph import is_body_graph_enabled
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.loop.dataloaders import resolve_data_seed
from halo.trainers.sft import DistributedSFTTrainer
from memory.chat import Batch, build_batch
from memory.delta import warm_delta_rule
from memory.mini import MemoryArguments, MemoryModel, evaluate
from memory.replicas import ReplicaGroup, TaskBlockSampler, task_of

logger = logging.getLogger(__name__)


class EpisodeCollator:
    """A batch of memory.people episodes as the tensors of memory.chat.Batch, by field name."""

    def __init__(self, tokenizer, args: MemoryArguments):
        self.tokenizer, self.args = tokenizer, args

    def __call__(self, episodes: list[dict]) -> dict:
        args = self.args
        batch = build_batch(
            self.tokenizer,
            episodes,
            args.memory_mode,
            args.answer_form,
            args.answer_target != "labels",
            args.echo,
            args.write_chunk_words,
        )
        return {field.name: getattr(batch, field.name) for field in fields(Batch)}


class MemoryTrainer(DistributedSFTTrainer):
    """Halo's SFT trainer with the memory (memory.mini.MemoryModel) installed after its adapters, the memory's
    parameters in their own optimizer group, and an episode's answer loss plus the weighted checks as the loss. One GPU
    per process: the memory joins the model after the trainer's wrap, outside Halo's data-parallel gradient sync, so
    several GPUs train one run as replicas (memory.replicas) that start from replica 0's weights, average their
    gradients before the clip and leave the saving to replica 0."""

    RECORDS_LOSS_METRICS = False

    def __init__(self, *args, memory_args: MemoryArguments, **kwargs):
        if get_global_world_size() > 1:
            raise ValueError(
                f"MemoryTrainer trains on one GPU per process: the memory is installed after the trainer wraps the "
                f"model, so {get_global_world_size()} ranks would not sync its gradients. Launch one process, or one "
                "per GPU with python -m memory.replicas."
            )
        if is_body_graph_enabled():
            raise ValueError(
                "HALO_CUDA_GRAPH_BODY replays the decoder body without its Python, and the memory layer inside it "
                "keeps per-forward state (what it writes, where it reads). Unset HALO_CUDA_GRAPH_BODY."
            )
        super().__init__(*args, **kwargs)
        self.memory_args = memory_args
        self.memory_model = MemoryModel(self.model, memory_args)
        if memory_args.init_adapters:
            with self.memory_model.bare_layers():
                if restore_adapters(memory_args.init_adapters, self.model, is_cp_mode=False) is None:
                    raise ValueError(
                        f"{memory_args.init_adapters} holds no adapter file: point init_adapters at a run's output"
                    )
        if memory_args.init_memory:
            self.memory_model.load(Path(memory_args.init_memory), vars(memory_args))
        if memory_args.train_only_gate:
            gate = self.memory_model.layer_memory.memory
            for param in self.model.parameters():
                param.requires_grad_(False)
            for param in (*gate.gate.parameters(), *gate.found.parameters()):
                param.requires_grad_(True)
        self.trained = [param for param in self.model.parameters() if param.requires_grad]
        self.replicas = None
        if memory_args.replicas > 1:
            self.replicas = ReplicaGroup(memory_args.replica_rank, memory_args.replicas, memory_args.replica_port)
            self.replicas.broadcast(self.trained)
        # The loss is an episode's own mean, so HF's num_items_in_batch scaling must not apply.
        self.model_accepts_loss_kwargs = False
        if self.memory_model.layer_memory is not None:
            warm_delta_rule(self.memory_model.layer_memory.memory)

    def create_optimizer(self, model=None):
        """Halo's optimizer over every trainable parameter but the memory's, then the memory's as a group of its own at
        `memory_learning_rate` with no weight decay; the scheduler, built after, scales both. With train_only_gate,
        torch's AdamW over the gate alone at `memory_learning_rate`, in fp32 as the memory's group trains: Halo's casts
        what it steps to bf16."""
        memory = self.memory_model.memory
        if self.optimizer is not None or memory is None:
            return super().create_optimizer(model)
        named = [(name, param) for name, param in memory.named_parameters() if param.requires_grad]
        if self.memory_args.train_only_gate:
            group = {
                "params": [param for _, param in named],
                "param_names": [f"memory.{name}" for name, _ in named],
                "lr": self.memory_args.memory_learning_rate,
                "weight_decay": 0.0,
            }
            self.optimizer = torch.optim.AdamW([group])
            return self.optimizer
        matrices = [] if self.memory_args.memory_optimizer == "adamw" else MemoryMuon.takes(named)
        taken = {id(param) for _, param in matrices}
        for _, param in named:
            param.requires_grad_(False)
        try:
            optimizer = super().create_optimizer(model)
        finally:
            for _, param in named:
                param.requires_grad_(True)
        rest = [(name, param) for name, param in named if id(param) not in taken]
        optimizer.add_param_group(
            {
                "params": [param for _, param in rest],
                "param_names": [f"memory.{name}" for name, _ in rest],
                "lr": self.memory_args.memory_learning_rate,
                "weight_decay": 0.0,
            }
        )
        if matrices:
            self.add_callback(MemoryMuon([param for _, param in matrices], optimizer.param_groups[-1]))
        return optimizer

    def _get_train_sampler(self, train_dataset=None):
        """With replicas or group_by_task, a TaskBlockSampler over the episodes' tasks (one task for all without
        group_by_task); else Halo's sampler."""
        args = self.memory_args
        if args.replicas == 1 and not args.group_by_task:
            return super()._get_train_sampler(train_dataset)
        dataset = self.train_dataset if train_dataset is None else train_dataset
        tasks = [
            task_of(questions, session, args.write_chunk_words) if args.group_by_task else "episode"
            for questions, session in zip(dataset["questions"], dataset["session"], strict=True)
        ]
        return TaskBlockSampler(
            tasks,
            self.args.per_device_train_batch_size,
            args.replicas,
            args.replica_rank,
            resolve_data_seed(self.args),
        )

    def training_step(self, model, inputs, num_items_in_batch=None):
        """COLLECTIVE with replicas on a window's last micro-batch: the gradients averaged over the replicas, before
        the trainer clips them."""
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.replicas is not None and self.accelerator.sync_gradients:
            self.replicas.average_gradients(self.trained)
        return loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, checks, _, _, _ = self.memory_model.losses(Batch(**inputs), self.args.device)
        args = self.memory_args
        weights = {
            "write": args.write_loss,
            "read": args.read_check,
            "match": args.match_loss,
            "chat": args.chat_loss,
            "gate": args.gate_loss,
            "gate_open": args.gate_open_loss,
            "policy": args.policy_loss,
            "gate_policy": args.gate_policy_loss,
            "gate_text_policy": args.gate_policy_loss,
        }
        total = loss + sum(weight * checks[name] for name, weight in weights.items())
        metrics = self._metrics["train" if model.training else "eval"]
        metrics["answer_loss"].append(loss.item())
        for name, value in checks.items():
            metrics[f"{name}_check"].append(value.item())
        return (total, None) if return_outputs else total

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        """The adapter under the bare model's layer names, then the memory's weights beside it in memory.pt; with
        replicas, replica 0 alone writes."""
        if self.replicas is not None and self.replicas.rank != 0:
            return
        with self.memory_model.bare_layers():
            super().save_model(output_dir, _internal_call)
        if is_global_main_process():
            out = Path(output_dir or self.args.output_dir)
            self.memory_model.save(
                out, {field.name: getattr(self.memory_args, field.name) for field in fields(MemoryArguments)}
            )


class MemoryMuon(TrainerCallback):
    """Steps the memory's matrices with torch.optim.Muon right after the run's optimizer steps the rest, at the learning
    rate the scheduler gave `group` (the memory's group in that optimizer) for that step, with no weight decay. Muon's
    update is scaled to AdamW's RMS, so the memory's AdamW learning rate carries over. A step whose gradients are not
    all finite moves none of them, as the run's optimizer skips one."""

    def __init__(self, params: list[torch.Tensor], group: dict):
        self.params, self.group = params, group
        self.muon = torch.optim.Muon(params, lr=group["lr"], weight_decay=0.0, adjust_lr_fn="match_rms_adamw")

    @staticmethod
    def takes(named: list[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
        """The (name, parameter) pairs Muon steps: matrices whose both sides are above 1."""
        return [(name, param) for name, param in named if param.ndim == 2 and min(param.shape) > 1]

    def on_optimizer_step(self, args, state, control, **kwargs):
        grads = [param.grad for param in self.params if param.grad is not None]
        if not grads or not bool(torch.stack([grad.isfinite().all() for grad in grads]).all()):
            return
        for group in self.muon.param_groups:
            group["lr"] = self.group["lr"]
        self.muon.step()


class WeightAverage(TrainerCallback):
    """An exponential moving average of the trained parameters in fp32, moved toward them by 1 - decay after every
    optimizer step; `swapped` puts it in their place for an evaluation or a save. Replicas hold the same weights, so
    each keeps the same average."""

    def __init__(self, params: list[torch.Tensor], decay: float):
        self.params, self.decay = params, decay
        self.average = [param.detach().float().clone() for param in params]

    def on_step_end(self, args, state, control, **kwargs):
        with torch.no_grad():
            for average, param in zip(self.average, self.params, strict=True):
                average.lerp_(param.detach().float(), 1 - self.decay)

    @contextmanager
    def swapped(self):
        kept = [param.detach().clone() for param in self.params]
        with torch.no_grad():
            for param, average in zip(self.params, self.average, strict=True):
                param.copy_(average)
        try:
            yield
        finally:
            with torch.no_grad():
                for param, value in zip(self.params, kept, strict=True):
                    param.copy_(value)


class EpisodeEvaluation(TrainerCallback):
    """Scores the eval episodes (memory.mini.evaluate) before the first step, every `eval_every` steps and after the
    last, and keeps the history; with a WeightAverage, which must be added before it, also the average as
    ema/<score>. Replicas score a share each and first check that they hold the same weights. Each score before the
    last also saves the weights in <output_dir>-last, which a later run can start from."""

    def __init__(self, trainer: MemoryTrainer, tokenizer, average: WeightAverage | None = None):
        self.trainer, self.tokenizer, self.average, self.history = trainer, tokenizer, average, []

    def _evaluate(self) -> dict:
        trainer = self.trainer
        return evaluate(
            trainer.memory_model,
            self.tokenizer,
            trainer.memory_args,
            trainer.args.per_device_train_batch_size,
            trainer.args.device,
            trainer.replicas,
        )

    def _score(self, step: int) -> None:
        trainer = self.trainer
        if trainer.replicas is not None:
            trainer.replicas.verify_identical(trainer.trained)
        result = {"step": step} | self._evaluate()
        if self.average is not None:
            with self.average.swapped():
                result |= {f"ema/{name}": value for name, value in self._evaluate().items()}
        self.history.append(result)
        if is_global_main_process():
            logger.info(f"step {step} {result}")

    def on_train_begin(self, args, state, control, **kwargs):
        self._score(state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step % self.trainer.memory_args.eval_every == 0 or step == state.max_steps or control.should_training_stop:
            self._score(step)
            if step < state.max_steps and not control.should_training_stop:
                self._save_last(args.output_dir, step)

    def _save_last(self, output_dir: str, step: int) -> None:
        """The weights at `step` in <output_dir>-last (and their average in <output_dir>-last-ema) with the history so
        far in its result.json, each save over the one before; the optimizer's state is not kept."""
        last = f"{output_dir}-last"
        self.trainer.save_model(last)
        if self.average is not None:
            with self.average.swapped():
                self.trainer.save_model(f"{last}-ema")
        if is_global_main_process() and (self.trainer.replicas is None or self.trainer.replicas.rank == 0):
            (Path(last) / "result.json").write_text(json.dumps({"step": step, "history": self.history}, indent=1))


class StopOnFile(TrainerCallback):
    """Ends the run, as after its last step, at the first step a multiple of `every` at which a file `stop` stands in
    output_dir; the last score and the saves follow. With replicas, replica 0's look decides for all. Must be added
    before EpisodeEvaluation, which scores the step it stops at."""

    def __init__(self, trainer: MemoryTrainer, every: int = 50):
        self.trainer, self.every = trainer, every

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every:
            return
        found = (Path(args.output_dir) / "stop").exists()
        if self.trainer.replicas is not None:
            found = self.trainer.replicas.gather(found)[0]
        if found:
            logger.info(f"step {state.global_step}: {args.output_dir}/stop found, the run ends here")
            control.should_training_stop = True


def build_trainer(args, memory_args: MemoryArguments, sft_config, model_config, dist_args) -> tuple:
    """The run's MemoryTrainer over the loaded model, its adapters and memory built and untrained, with the tokenizer
    and the script context."""
    sinks_policy = SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    attn_default = plan_row_attention(model_config, sft_config, sinks_policy=sinks_policy).attn_default
    context = init_training_script(
        args, sft_config, model_config, dist_args, script_prefix="memory", trainer_cls=MemoryTrainer
    )
    (datasets, _), dataset_presharded = load_script_datasets(
        args, context.parallelism_config, loader=load_datasets_auto, conversation_field=None
    )
    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=False, attn_default=attn_default)
    model = policy.model
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)
    callbacks = configure_balancing_and_build_callbacks(
        args, sft_config, model, context, train_dataset=datasets["train"]
    )
    disable_trl_dataset_prep(sft_config)
    trainer = MemoryTrainer(
        model=model,
        args=sft_config,
        train_dataset=datasets["train"],
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=EpisodeCollator(tokenizer, memory_args),
        callbacks=callbacks,
        memory_args=memory_args,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=dataset_presharded),
    )
    return trainer, tokenizer, context


def main():
    args, memory_args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, MemoryArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    trainer, tokenizer, context = build_trainer(args, memory_args, sft_config, model_config, dist_args)
    trainer.add_callback(StopOnFile(trainer))
    average = WeightAverage(trainer.trained, memory_args.ema_decay) if memory_args.ema_decay else None
    if average is not None:
        trainer.add_callback(average)
    evaluation = EpisodeEvaluation(trainer, tokenizer, average)
    trainer.add_callback(evaluation)
    run_trainer(trainer, context, method_name="memory")
    trainer.save_model()
    if average is not None:
        with average.swapped():
            trainer.save_model(f"{sft_config.output_dir}-ema")
    if is_global_main_process() and (trainer.replicas is None or trainer.replicas.rank == 0):
        result = {"config": vars(memory_args), "history": evaluation.history}
        (Path(sft_config.output_dir) / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    with_distributed_teardown(main)()
