"""A one-GPU run's frozen bf16 routed experts traded mid-run for banks of the release's own NVFP4/MXFP8 bytes, read
again from the checkpoint the run loaded, and back: each bank must dequantize to the loaded weights bit for bit, so
the run trains on the same weights in about a third of their memory."""

from __future__ import annotations

import copy
import logging

import torch
import torch.nn as nn

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.checkpoint.weights_source import weights_read_at, weights_read_from
from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.lazy_safetensors.conversion_selection import family_key_mapping
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader
from halo.model_loading.lazy_safetensors.meta_shell import build_config_meta_shell
from halo.model_loading.parallel.frozen_experts import apply_frozen_bank_slots, supports_frozen_experts
from halo.model_loading.parallel.lazy_plan import WeightPlanner
from halo.model_loading.parallel.model_source import resolve_model_source
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model, unwrap_toolkit_wrappers
from halo.models.moe.family_specs import find_moe_family_spec_for_config
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)


def _planned_targets(key: str, disk_to_model: dict[str, str], fanout: dict) -> set[str]:
    return {target for target, _ in fanout[key]} if key in fanout else {disk_to_model.get(key, key)}


class PackedExpertSwap:
    """Packs and unpacks the EP layers of one live model, from the release at ``source_dir``."""

    def __init__(self, source_dir: str):
        self.source_dir = source_dir
        self.packed: list[EPFrozenBankMixin] = []

    def reject_model_without_adapters(self, model: nn.Module) -> None:
        """Refuse a model that trains no PEFT adapter: a save of the whole model would export no packed expert."""
        if find_peft_model(unwrap_toolkit_wrappers(model)) is None:
            raise ValueError(
                "HALO_GRADIENT_CHECKPOINTING_PLAN_PACKED_EXPERTS packs the frozen experts of an adapter run, which "
                "saves its adapters alone: a save of the whole model exports no packed expert. Train with use_peft: "
                "true, or unset it."
            )

    def pack(self, model: nn.Module) -> None:
        """Trade every EP layer's frozen bf16 experts the release stores packed for its banks, one layer at a time, so
        about one layer's bf16 and banks are held twice. Raises before any trade on a model without adapters, and on a
        layer whose banks do not decode to its weights, that layer's parameters kept."""
        self.reject_model_without_adapters(model)
        live = base_transformers_model(model)
        shell = build_config_meta_shell(
            type(live), copy.deepcopy(live.config), torch.bfloat16, trust_remote_code=False
        )
        apply_frozen_bank_slots(shell, self.source_dir)
        weight_map = resolve_checkpoint_weights(self.source_dir).weight_map
        disk_to_model, fanout = family_key_mapping(shell, list(weight_map))
        model_keys = set(shell.state_dict())
        slots = find_moe_family_spec_for_config(live.config).frozen_expert_slots
        slot_buffers = {
            name
            for slot in slots
            for name in (slot.weight, slot.scale, slot.global_scale, slot.global_denominator)
            if name is not None
        }
        # Each packed container by the path of the MoE block holding it, which the live EP layer replaced.
        containers = {
            name.rpartition(".")[0]: (name, module)
            for name, module in shell.named_modules()
            if all(slot.weight in module._buffers for slot in slots)
        }
        device = str(next(live.parameters()).device)
        loader = SafetensorsWeightLoader(self.source_dir, weight_map, device=device)
        for name, layer in named_ep_layers(live):
            if name not in containers:
                continue  # the release stores this layer's experts as floats
            container_name, container = containers[name]
            buffers = slot_buffers & set(container._buffers)
            targets = {f"{container_name}.{buffer}" for buffer in buffers}
            layer_map = {
                key: shard
                for key, shard in weight_map.items()
                if _planned_targets(key, disk_to_model, fanout) & targets
            }
            plans = WeightPlanner(None).build(layer_map, disk_to_model, model_keys, fanout=fanout)
            loader.load_into_model(shell, plans, dtype=torch.bfloat16)
            layer.pack_expert_params(container)
            self.packed.append(layer)
            for buffer in buffers:
                container._buffers[buffer] = container._buffers[buffer].to("meta")
        if not self.packed:
            raise ValueError(f"{self.source_dir} stores no EP layer's experts packed, so none trades for banks.")
        torch.cuda.empty_cache()
        if is_global_main_process():
            logger.info(
                f"Packed the frozen experts of {len(self.packed)} MoE layers into the release's banks, each "
                f"decoding to the loaded bf16 weights bit for bit."
            )

    def unpack(self) -> None:
        """Put back every packed layer's bf16 expert parameters, decoded from its banks."""
        for layer in self.packed:
            layer.unpack_expert_params()
        self.packed = []
        torch.cuda.empty_cache()


def build_packed_expert_swap(model: nn.Module, parallelism_config: ParallelismConfig) -> PackedExpertSwap:
    """The swap of ``model``'s experts from the checkpoint its weights were read from. Raises with every reason the run
    cannot take one: a run of several ranks, low-precision expert GEMMs, a merged expert-adapter save, a family without
    frozen banks, experts already packed, or weights read from no checkpoint."""
    layers = [layer for _, layer in named_ep_layers(model)]
    source = weights_read_from(model)
    reasons = []
    if get_global_world_size() > 1:
        reasons.append(
            f"it runs on one rank, and this run has {get_global_world_size()}; frozen_quantized_experts keeps an "
            f"expert-parallel run's experts packed from the load"
        )
    if parallelism_config.lowp.enabled and parallelism_config.lowp.apply_moe_experts:
        reasons.append("a bank's GEMM runs in bf16, and this run quantizes its expert GEMMs (lowp)")
    if parallelism_config.merge_expert_lora_on_save:
        reasons.append("no gather exports a bank, and merge_expert_lora_on_save gathers the experts at every save")
    if not layers or not supports_frozen_experts(find_moe_family_spec_for_config(model.config)):
        reasons.append(f"{getattr(model.config, 'model_type', None)!r} has no EP layer that holds frozen banks")
    elif any(layer.has_frozen_banks for layer in layers):
        reasons.append("the experts are packed already (frozen_quantized_experts)")
    elif any(layer.has_frozen_fp8_experts for layer in layers):
        reasons.append("the experts run on FP8 with their bf16 weights freed (HALO_FROZEN_EXPERTS_FP8)")
    if source is None:
        reasons.append("the weights were drawn (init_from_scratch), not read from a release")
    if reasons:
        raise ValueError(
            "HALO_GRADIENT_CHECKPOINTING_PLAN_PACKED_EXPERTS cannot pack this run's experts: "
            + "; ".join(reasons)
            + ". Unset it."
        )
    return PackedExpertSwap(resolve_model_source(source, weights_read_at(model), tag="packed_experts").local_dir)
