#!/usr/bin/env python
"""Trains the looped gpt-oss-20b with Halo's offline GRPO on one GPU, over groups of the loop's own vLLM rollouts
graded right or wrong (looped.data groups). The loop starts from `loop_init`, with per-pass attention adapters of rank
`loop_adapter_rank` that start at zero; the base stays frozen, the first pass stays the stock model, and the run saves
the bridge alone (loop.json and loop_bridge.safetensors in output_dir). With a LoRA recipe and no loop it trains the
LoRA control, starting from `adapter_init` (a saved PEFT adapter) when set.

  python -m looped.grpo looped/recipes/grpo-t3.yaml --loop_init=<dir> --output_dir=$RUN_DIR/output
  python -m looped.grpo looped/recipes/grpo-lora.yaml [--adapter_init=<dir>] --output_dir=$RUN_DIR/output
"""

import logging
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_model_and_tokenizer,
    log_model_info,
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
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from looped.train import LoopArguments, install_loop_from_args, require_trained_bridge, save_bridge
from scripts.training.grpo.offline import render_offline_grpo_row

logger = logging.getLogger(__name__)


@dataclass
class AdapterStartArguments:
    adapter_init: str | None = field(
        default=None, metadata={"help": "A saved PEFT adapter directory the LoRA starts from instead of zero."}
    )


def _load_adapter(model, directory: str) -> None:
    """Loads a saved adapter into the run's LoRA; raises unless it fills every adapter tensor and nothing else."""
    peft_model = next((module for module in model.modules() if isinstance(module, PeftModel)), None)
    if peft_model is None:
        raise ValueError("adapter_init needs a LoRA run: the recipe sets no use_peft adapters to load into")
    state = load_file(str(Path(directory) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(peft_model, state)
    missing = [key for key in result.missing_keys if "lora_" in key]
    if result.unexpected_keys or missing:
        raise ValueError(
            f"adapter {directory} does not match the run's LoRA: unexpected {result.unexpected_keys[:4]}, "
            f"missing {missing[:4]}; start from an adapter of the same recipe"
        )
    logger.info(f"LoRA starts from {directory}: {len(state)} tensors")


class LoopedOfflineGRPOTrainer(OfflineGRPOTrainer):
    """Halo's offline GRPO trainer whose save writes the loop's bridge alone when a loop is installed."""

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        if not save_bridge(self.model, output_dir or self.args.output_dir):
            return super().save_model(output_dir, _internal_call)
        return None


def main():
    args, loop_args, start_args, grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments,
        LoopArguments,
        AdapterStartArguments,
        OfflineGRPOConfig,
        ModelArguments,
        ParallelismArguments,
    )
    if get_global_world_size() > 1:
        raise ValueError("looped.grpo runs on one GPU: launch it with python, not torchrun")
    if grpo_config.kl_beta:
        raise ValueError(
            "looped.grpo trains with kl_beta: 0: its reference sweep scores the policy at run start, a loop whose "
            "bridge is not zero, and would anchor to the loop instead of the stock model"
        )
    context = init_training_script(
        args, grpo_config, model_config, dist_args, script_prefix="looped-grpo", trainer_cls=LoopedOfflineGRPOTrainer
    )
    datasets, dataset_presharded = load_script_datasets(
        args, context.parallelism_config, conversation_field=args.conversation_field
    )
    attn_default = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=False
    )
    model, tokenizer = load_model_and_tokenizer(context, grpo_config, model_config, args, attn_default=attn_default)
    install_loop_from_args(model, loop_args)
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=grpo_config.max_prompt_length,
        max_completion_length=grpo_config.max_completion_length,
    )
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    require_trained_bridge(model)
    log_model_info(model, tokenizer)
    datasets = coordinated_map(
        datasets,
        partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
        desc="Applying chat templates",
        num_proc=resolve_map_num_proc(grpo_config.dataset_num_proc),
    )
    callbacks = configure_balancing_and_build_callbacks(args, grpo_config, model, context)
    trainer = LoopedOfflineGRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=datasets["train"],
        eval_dataset=datasets["test"],
        processing_class=tokenizer,
        peft_config=peft_config,
        ref_model=None,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=False,
    )
    if start_args.adapter_init is not None:
        _load_adapter(trainer.model, start_args.adapter_init)
    trained = {name: param.numel() for name, param in trainer.model.named_parameters() if param.requires_grad}
    if is_global_main_process():
        logger.info(f"trained: {sum(trained.values()):,} parameters in {len(trained)} tensors")
    run_trainer(trainer, context, method_name="looped offline GRPO")
    trainer.save_model()


if __name__ == "__main__":
    with_distributed_teardown(main)()
