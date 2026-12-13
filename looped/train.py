#!/usr/bin/env python
"""Trains the looped gpt-oss-20b, or its LoRA control, on one GPU with Halo's SFT path: Halo parses the recipe, loads
the model (bf16 experts, live frozen sinks), renders the chat rows with the recipe's template and runs its SFT
trainer. With `loop_passes` above 1 (or a `loop_init` to start from) the loop (looped.model) is installed right after
the load, before Halo freezes everything but the recipe's `unfreeze_layers_patterns`; the run then saves the bridge
alone (loop.json and loop_bridge.safetensors in output_dir). With `loop_passes: 1` it is Halo's own LoRA run.

  python -m looped.train looped/recipes/loop-t3.yaml --output_dir=$RUN_DIR/output
"""

import logging
from dataclasses import dataclass, field, replace

from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.collator_rules import evaluation_batch_size
from halo.data.collators.factory import select_data_collator
from halo.data.sources.loading import load_datasets_auto
from halo.entrypoints.data_setup import disable_trl_dataset_prep, load_script_datasets, prepare_chat_text_split
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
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
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer
from looped.bridge import LoopSpec, read_loop
from looped.model import install_loop, save_loop

logger = logging.getLogger(__name__)


@dataclass
class LoopArguments:
    loop_passes: int = field(default=1, metadata={"help": "Passes of the block per forward; 1 installs no loop."})
    loop_start: int = field(default=8, metadata={"help": "First decoder layer of the looped block."})
    loop_end: int = field(default=16, metadata={"help": "Decoder layer after the looped block."})
    loop_rank: int = field(default=1536, metadata={"help": "Rank of the bridge's mix of block input and output."})
    loop_max_passes: int = field(default=8, metadata={"help": "Passes the bridge keeps a pass embedding for."})
    loop_adapter_rank: int = field(
        default=0, metadata={"help": "Rank of the per-pass attention adapters on every later pass; 0 adds none."}
    )
    loop_init: str | None = field(
        default=None,
        metadata={
            "help": "A saved loop to start from, at loop_passes; adapters it lacks start at zero. Its spec replaces "
            "loop_start, loop_end, loop_rank and loop_max_passes."
        },
    )


def install_loop_from_args(model, loop_args: LoopArguments) -> None:
    """Installs the loop the arguments describe, from loop_init when given; raises on a saved bridge whose tensors
    differ from the spec's other than adapters it does not hold yet."""
    adapters = {
        "adapter_rank": loop_args.loop_adapter_rank,
        "adapter_passes": loop_args.loop_passes - 1 if loop_args.loop_adapter_rank else 0,
    }
    if loop_args.loop_init is None:
        if loop_args.loop_passes > 1:
            spec = LoopSpec(
                start=loop_args.loop_start,
                end=loop_args.loop_end,
                passes=loop_args.loop_passes,
                rank=loop_args.loop_rank,
                max_passes=loop_args.loop_max_passes,
                **adapters,
            )
            install_loop(model, spec)
        return
    spec, state = read_loop(loop_args.loop_init, loop_args.loop_passes)
    if not spec.adapter_rank:
        spec = replace(spec, **adapters)
    missing, unexpected = install_loop(model, spec).load_state_dict(state, strict=False)
    if unexpected or any(not name.startswith("adapters.") for name in missing):
        raise ValueError(
            f"the loop in {loop_args.loop_init} does not fit its spec with these adapters: missing {missing}, "
            f"unexpected {unexpected}"
        )


def require_trained_bridge(model) -> None:
    bridge = getattr(model.model, "loop", None)
    frozen = [name for name, param in bridge.named_parameters() if not param.requires_grad] if bridge else []
    if frozen:
        raise ValueError(
            f"the loop bridge's {frozen} stay frozen, so the loop never trains past its zero gate: unfreeze the "
            f'bridge module itself with unfreeze_layers_patterns: ["model.loop"]'
        )


def save_bridge(model, output_dir: str) -> bool:
    """Writes the loop's spec and bridge alone into output_dir when a loop is installed (the base is frozen and
    unchanged); returns whether it did."""
    if getattr(model.model, "loop", None) is None:
        return False
    if is_global_main_process():
        save_loop(model, output_dir)
    return True


class LoopedSFTTrainer(DistributedSFTTrainer):
    """Halo's SFT trainer whose save writes the loop's bridge alone when a loop is installed."""

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        if not save_bridge(self.model, output_dir or self.args.output_dir):
            return super().save_model(output_dir, _internal_call)
        return None


def main():
    args, loop_args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, LoopArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    if get_global_world_size() > 1:
        raise ValueError("looped.train runs on one GPU: launch it with python, not torchrun")
    sinks_policy = SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    attn_default = plan_row_attention(model_config, sft_config, sinks_policy=sinks_policy).attn_default
    context = init_training_script(
        args, sft_config, model_config, dist_args, script_prefix="looped", trainer_cls=LoopedSFTTrainer
    )
    (datasets, _), dataset_presharded = load_script_datasets(
        args, context.parallelism_config, loader=load_datasets_auto, conversation_field=args.conversation_field
    )
    policy = load_policy_model(context, sft_config, model_config, args, vlm_run=False, attn_default=attn_default)
    model = policy.model
    install_loop_from_args(model, loop_args)
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, False)
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    require_trained_bridge(model)
    log_model_info(model, tokenizer)

    train_dataset, eval_dataset = prepare_chat_text_split(
        datasets, tokenizer, args, sft_config, model.config, model.generation_config, desc="Processing dataset"
    )
    collator = select_data_collator(
        tokenizer=tokenizer,
        padding_free=sft_config.padding_free,
        packing=sft_config.packing,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        pad_to_multiple_of=sft_config.pad_to_multiple_of,
        use_context_parallel=False,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        model_config=model.config,
        generation_config=model.generation_config,
        per_device_train_batch_size=sft_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(sft_config),
        keeps_packed_rows=False,
        allow_cross_document_linear_attention=False,
        emit_varlen_one_document=True,
    )
    if is_global_main_process():
        labels = collator([train_dataset[0]])["labels"][0]
        logger.info(f"first row trains on: {tokenizer.decode(labels[labels != -100])!r}")
    callbacks = configure_balancing_and_build_callbacks(args, sft_config, model, context)
    disable_trl_dataset_prep(sft_config)
    trainer = LoopedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=dataset_presharded),
    )
    trained = {name: param.numel() for name, param in trainer.model.named_parameters() if param.requires_grad}
    if is_global_main_process():
        logger.info(
            f"trained: {sum(trained.values()):,} parameters in {len(trained)} tensors, e.g. {list(trained)[:6]}"
        )
    run_trainer(trainer, context, method_name="looped SFT")
    trainer.save_model()


if __name__ == "__main__":
    with_distributed_teardown(main)()
