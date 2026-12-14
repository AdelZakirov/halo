"""Tiny Inkling 2 checkpoints in the release's own layout: NVFP4 routed experts on the early layers and MXFP8 on the
last ones (``thinkingmachines/Inkling-2-Small`` ships 40 + 8, ``-Mini`` 20 + 4), ``model.llm.*`` names, interleaved
``w13``. Beside each release-format checkpoint, its exact bf16 dequantization, which transformers loads as the
reference."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import weakref
from collections.abc import Iterator

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.quantization import quantize_mxfp8, quantize_nvfp4
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_message_recompute
from halo.models.gradient_checkpointing import in_backward_pass

# K stays a multiple of both block sizes (16, 32) on both projections; 6 layers at 3 per attention-residual block
# cover two blocks, and the default layer types put the one full-attention layer last.
TINY_INKLING2_TEXT = {
    "hidden_size": 128,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2,
    "swa_head_dim": 32,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "vocab_size": 512,
    "unpadded_vocab_size": 500,
    "sliding_window_size": 16,
    "rel_extent": 16,
    "d_rel": 4,
    "n_layers_per_attn_res_block": 3,
    "eos_token_id": 2,
}
TINY_INKLING2_VISION = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "text_hidden_size": TINY_INKLING2_TEXT["hidden_size"],
    "projection_hidden_dim": 32,
}
# The release's split, scaled down: the last layers' experts are MXFP8.
TINY_INKLING2_MXFP8_LAYERS = frozenset({4, 5})
# Inkling-2-Mini's layout, scaled down: four blocks of two layers, the middle two looped three times. The looped span
# holds sliding and full-attention layers and two blocks, as the release's (layers 6-17 of 24, blocks of six) does: a
# span of one block hands the message read no finished block of the previous pass, only its partial one.
TINY_INKLING2_LOOP_TEXT = {
    **TINY_INKLING2_TEXT,
    "num_hidden_layers": 8,
    "n_layers_per_attn_res_block": 2,
    "loop_layer_index_start": 2,
    "loop_layer_index_end": 6,
    "loop_num_passes": 3,
    "loop_gate_rank": 8,
}
TINY_INKLING2_LOOP_MXFP8_LAYERS = frozenset({6, 7})
MESSAGE_RECOMPUTE_KNOB = "HALO_INKLING2_MESSAGE_RECOMPUTE"
RELATIVE_LOGIT_RECOMPUTE_KNOB = "HALO_INKLING2_RELATIVE_LOGIT_RECOMPUTE"
NVFP4_OUTER_SCALE_DENOMINATOR = 448.0 * 6.0

_EXPERT_KEY = "model.llm.layers.{layer}.mlp.experts.{proj}"


def excite_messages(model) -> None:
    """Inkling-2-Mini's message queries start at zero, which makes every message a plain mean over the blocks, and its
    message-gate projections at zero, which keeps every message out of the later passes: give both values."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("message_input.query"):
                param.normal_()
            elif "_message_gate." in name and "_gate_proj." in name:
                param.normal_(std=0.2)


@contextlib.contextmanager
def message_recompute() -> Iterator[None]:
    """``HALO_INKLING2_MESSAGE_RECOMPUTE``'s patches for the block, Mini's message read and looped layer classes put
    back as they were after it."""
    residual = loop_modeling.Inkling2LoopMessageAttentionResidual
    layers = (loop_modeling.Inkling2LoopSlidingLoopDecoderLayer, loop_modeling.Inkling2LoopFullLoopDecoderLayer)
    read, calls = residual.forward, [layer.__dict__.get("__call__") for layer in layers]
    previous = os.environ.get(MESSAGE_RECOMPUTE_KNOB)
    os.environ[MESSAGE_RECOMPUTE_KNOB] = "1"
    try:
        apply_inkling2_message_recompute()
        yield
    finally:
        if previous is None:
            del os.environ[MESSAGE_RECOMPUTE_KNOB]
        else:
            os.environ[MESSAGE_RECOMPUTE_KNOB] = previous
        residual.forward = read
        for layer, call in zip(layers, calls, strict=True):
            if call is not None:
                layer.__call__ = call
            elif "__call__" in layer.__dict__:
                del layer.__call__


@contextlib.contextmanager
def recorded_messages() -> Iterator[list[weakref.ref]]:
    """A weak reference to every message Mini's message read returns in the block, in call order."""
    residual = loop_modeling.Inkling2LoopMessageAttentionResidual
    read = residual.forward
    refs: list[weakref.ref] = []

    def recording(self, *args, **kwargs):
        messages = read(self, *args, **kwargs)
        refs.append(weakref.ref(messages))
        return messages

    residual.forward = recording
    try:
        yield refs
    finally:
        residual.forward = read


@contextlib.contextmanager
def relative_logit_recompute() -> Iterator[None]:
    """``HALO_INKLING2_RELATIVE_LOGIT_RECOMPUTE`` on in the block, which the relative bias reads at each call."""
    previous = os.environ.get(RELATIVE_LOGIT_RECOMPUTE_KNOB)
    os.environ[RELATIVE_LOGIT_RECOMPUTE_KNOB] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ[RELATIVE_LOGIT_RECOMPUTE_KNOB]
        else:
            os.environ[RELATIVE_LOGIT_RECOMPUTE_KNOB] = previous


@contextlib.contextmanager
def recorded_relative_logits() -> Iterator[tuple[list[weakref.ref], list[weakref.ref]]]:
    """Weak references to the relative logits the patched bias makes in the block: those of a forward with gradients,
    a checkpoint's recompute included, and those made again without gradients inside a backward."""
    product = inkling2_family._relative_logits
    made: list[weakref.ref] = []
    remade: list[weakref.ref] = []

    def recording(relative_states, proj):
        logits = product(relative_states, proj)
        if torch.is_grad_enabled():
            made.append(weakref.ref(logits))
        elif in_backward_pass():
            remade.append(weakref.ref(logits))
        return logits

    inkling2_family._relative_logits = recording
    try:
        yield made, remade
    finally:
        inkling2_family._relative_logits = product


def tiny_inkling2_config() -> Inkling2Config:
    return Inkling2Config(text_config=dict(TINY_INKLING2_TEXT), vision_config=dict(TINY_INKLING2_VISION))


def tiny_inkling2_loop_config() -> Inkling2LoopConfig:
    return Inkling2LoopConfig(text_config=dict(TINY_INKLING2_LOOP_TEXT), vision_config=dict(TINY_INKLING2_VISION))


def quantize_release_bank(weight: torch.Tensor, quant_format: str) -> tuple[FrozenExpertBank, dict[str, torch.Tensor]]:
    """One ``[E, N, K]`` expert tensor in a release format: the bank, and the tensors the release stores keyed by their
    suffix on the weight's name."""
    if quant_format == "mxfp8":
        per_expert = [quantize_mxfp8(expert.float(), axis=-1) for expert in weight]
        data = torch.stack([q.data for q in per_expert])
        scales = torch.stack([q.scales for q in per_expert])
        return FrozenExpertBank("mxfp8", data, scales), {"": data, "_scale": scales}
    per_expert = [quantize_nvfp4(expert.float(), axis=-1) for expert in weight]
    data = torch.stack([q.data for q in per_expert])
    scales = torch.stack([q.scales for q in per_expert])
    global_scale = torch.stack([q.global_scale.reshape(()) for q in per_expert]).float()
    stored = {
        "": data,
        "_scale": scales,
        "_amax": global_scale * NVFP4_OUTER_SCALE_DENOMINATOR,
        "_outer_scale_denominator": torch.tensor([NVFP4_OUTER_SCALE_DENOMINATOR]),
    }
    return FrozenExpertBank("nvfp4", data, scales, global_scale), stored


def _quant_config(num_layers: int, mxfp8_layers: frozenset[int]) -> dict:
    """The release's ``hf_quant_config.json`` groups for the expert tensors; the rest of its manifest is omitted."""

    def group(fmt: str, block: int) -> dict:
        layers = [i for i in range(num_layers) if (i in mxfp8_layers) == (fmt == "mxfp8")]
        return {
            "compute_dtype": fmt,
            "weight_block_shape": [1, block] if fmt == "nvfp4" else [32, 32],
            "tensors": [_EXPERT_KEY.format(layer=i, proj=p) for i in layers for p in ("w13_weight", "w2_weight")],
            **({"weight_scale_format": "amax_denominator"} if fmt == "nvfp4" else {}),
        }

    return {"quant_method": "inkling2", "model": {"parameter_groups": [group("nvfp4", 16), group("mxfp8", 32)]}}


def write_tiny_inkling2_release(release_dir: str, reference_dir: str, seed: int = 0, *, loop: bool = False) -> None:
    """``release_dir``: the release layout (packed experts, modelopt ``quantization_config``, no
    ``transformers_version``). ``reference_dir``: the same weights with the experts dequantized to bf16, loadable by
    ``from_pretrained``. ``loop``: Inkling-2-Mini's, whose save also carries the message gates and queries."""
    torch.manual_seed(seed)
    if loop:
        config, model_cls, mxfp8_layers = (
            tiny_inkling2_loop_config(),
            Inkling2LoopForConditionalGeneration,
            TINY_INKLING2_LOOP_MXFP8_LAYERS,
        )
    else:
        config, model_cls, mxfp8_layers = (
            tiny_inkling2_config(),
            Inkling2ForConditionalGeneration,
            TINY_INKLING2_MXFP8_LAYERS,
        )
    model = model_cls(config).to(torch.bfloat16)
    if loop:
        # Zero at init; distinct values let a merge in the wrong order show.
        with torch.no_grad():
            model.model.language_model.message_input.query.normal_()
    model.save_pretrained(reference_dir)
    weights_path = os.path.join(reference_dir, "model.safetensors")
    with safe_open(weights_path, framework="pt") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118 - not a mapping

    release, reference = dict(tensors), dict(tensors)
    num_layers = config.text_config.num_hidden_layers
    for layer in range(num_layers):
        for proj in ("w13_weight", "w2_weight"):
            key = _EXPERT_KEY.format(layer=layer, proj=proj)
            quant_format = "mxfp8" if layer in mxfp8_layers else "nvfp4"
            bank, stored = quantize_release_bank(tensors[key], quant_format)
            del release[key]
            release.update({f"{key}{suffix}": tensor.contiguous() for suffix, tensor in stored.items()})
            reference[key] = bank.dequantize_linear()

    save_file(reference, weights_path, metadata={"format": "pt"})
    os.makedirs(release_dir, exist_ok=True)
    save_file(release, os.path.join(release_dir, "model.safetensors"), metadata={"format": "pt"})
    for name in os.listdir(reference_dir):
        if name not in ("model.safetensors", "config.json"):
            shutil.copy(os.path.join(reference_dir, name), os.path.join(release_dir, name))

    with open(os.path.join(reference_dir, "config.json")) as handle:
        release_config = json.load(handle)
    release_config.pop("transformers_version", None)
    release_config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    with open(os.path.join(release_dir, "config.json"), "w") as handle:
        json.dump(release_config, handle, indent=2)
    with open(os.path.join(release_dir, "hf_quant_config.json"), "w") as handle:
        json.dump(_quant_config(num_layers, mxfp8_layers), handle, indent=2)
