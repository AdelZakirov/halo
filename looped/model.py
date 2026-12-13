"""The loop: decoder layers [start, end) of a GPT-OSS or SmolLM3 model run `passes` times per forward. A LoopBridge builds each
later pass's input from the block's input and the previous pass's output, and merges that pass's output through a gate
that starts at zero, so an untrained bridge leaves the stock logits bit for bit at any number of passes. Every layer
call keeps its own KV-cache slot: the stock layers keep theirs, and each later pass's block layers take slots past the
last layer, of their own attention type, so a cached generation sees what a full forward sees."""

import copy
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import PreTrainedModel
from transformers.cache_utils import DYNAMIC_LAYER_TYPE_MAPPING, DynamicCache, get_layer_types_and_kwargs
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, MoeModelOutputWithPast
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssModel
from transformers.models.smollm3.modeling_smollm3 import SmolLM3Model
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from looped.bridge import BRIDGE_FILE, SPEC_FILE, LoopBridge, LoopSpec, PassAdapter, read_loop


class _PassSlots:
    """The cache as one later pass's block layers see it: a layer's update lands in that pass's own slot."""

    def __init__(self, cache: DynamicCache, shift: int):
        self.cache, self.shift = cache, shift

    def update(self, key_states, value_states, layer_idx: int, *args, **kwargs):
        return self.cache.update(key_states, value_states, layer_idx + self.shift, *args, **kwargs)


def _first_slot(config, spec: LoopSpec, pass_index: int) -> int:
    return config.num_hidden_layers + (pass_index - 1) * spec.block_length


def ensure_pass_slots(cache: DynamicCache, config, spec: LoopSpec) -> None:
    """Appends to a cache built from the model's config one slot per later-pass layer call, each of the attention type
    of the layer it serves (a sliding layer's slot keeps only its window, as the stock slot does)."""
    if not isinstance(cache, DynamicCache) or cache.layer_class_to_replicate is not None:
        raise TypeError(
            f"the loop needs a DynamicCache built from the model's config, which types every slot; got "
            f"{type(cache).__name__}{' without a config' if isinstance(cache, DynamicCache) else ''}"
        )
    types, kwargs = get_layer_types_and_kwargs(config.get_text_config(decoder=True))
    for slot in range(len(cache.layers), _first_slot(config, spec, spec.passes)):
        layer = spec.start + (slot - config.num_hidden_layers) % spec.block_length
        cache.layers.append(DYNAMIC_LAYER_TYPE_MAPPING[types[layer]](**kwargs[layer]))


class LoopedModelMixin:
    """A decoder whose layers [loop_spec.start, loop_spec.end) run loop_spec.passes times; built by install_loop."""

    output_class: type = BaseModelOutputWithPast
    loop_spec: LoopSpec
    loop: LoopBridge
    pass_layers: nn.ModuleList  # pass_layers[p][i]: the block's i-th layer on later pass p + 1, its adapters applied

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: DynamicCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        spec = self.loop_spec
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if cache is not None:
            ensure_pass_slots(cache, self.config, spec)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
            }
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            causal_mask_mapping = {kind: builders[kind](**mask_kwargs) for kind in set(self.config.layer_types)}
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        def run(index: int, hidden: torch.Tensor, layer_cache, pass_index: int = 0) -> torch.Tensor:
            layer = (
                self.layers[index]
                if pass_index == 0 or not self.pass_layers
                else self.pass_layers[pass_index - 1][index - spec.start]
            )
            return layer(
                hidden,
                attention_mask=causal_mask_mapping[self.config.layer_types[index]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=layer_cache,
                use_cache=use_cache,
                **kwargs,
            )

        # No gradient can reach the layers up to the first pass's end when none of them trains: keep their activations.
        front_trains = inputs_embeds.requires_grad or any(
            param.requires_grad for param in self.layers[: spec.end].parameters()
        )
        hidden = inputs_embeds
        with nullcontext() if front_trains else torch.no_grad():
            for index in range(spec.start):
                hidden = run(index, hidden, cache)
            block_input = hidden
            for index in range(spec.start, spec.end):
                hidden = run(index, hidden, cache)
        for pass_index in range(1, spec.passes):
            pass_cache = None
            if cache is not None:
                pass_cache = _PassSlots(cache, _first_slot(self.config, spec, pass_index) - spec.start)
            output = self.loop.pass_input(pass_index, block_input, hidden)
            for index in range(spec.start, spec.end):
                output = run(index, output, pass_cache, pass_index)
            hidden = self.loop.merge(hidden, output)
        for index in range(spec.end, self.config.num_hidden_layers):
            hidden = run(index, hidden, cache)
        return self.output_class(last_hidden_state=self.norm(hidden), cache=cache)


class LoopedGptOssModel(LoopedModelMixin, GptOssModel):
    output_class = MoeModelOutputWithPast


class LoopedSmolLM3Model(LoopedModelMixin, SmolLM3Model):
    pass


_LOOPED_CLASSES = {GptOssModel: LoopedGptOssModel, SmolLM3Model: LoopedSmolLM3Model}


class _AdaptedProjection(nn.Module):
    """A projection plus its pass's adapter. The adapter stays out of this module's children: it is the bridge's, so
    the bridge alone holds, moves and saves it."""

    def __init__(self, base: nn.Linear, adapter: PassAdapter):
        super().__init__()
        self.base = base
        object.__setattr__(self, "adapter", adapter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.adapter(x)


def _adapted_layer(layer: nn.Module, adapters: nn.ModuleDict) -> nn.Module:
    """A view of a decoder layer that shares all its modules but runs its attention projections through `adapters`:
    a layer of its own, so a checkpointed later pass recomputes through the same adapters it ran forward with."""
    attention = copy.copy(layer.self_attn)
    attention._modules = dict(layer.self_attn._modules)
    for name, adapter in adapters.items():
        attention._modules[f"{name}_proj"] = _AdaptedProjection(layer.self_attn._modules[f"{name}_proj"], adapter)
    view = copy.copy(layer)
    view._modules = {**layer._modules, "self_attn": attention}
    return view


def install_loop(model: PreTrainedModel, spec: LoopSpec) -> LoopBridge:
    """Turns a loaded GPT-OSS or SmolLM3 into its looped form, with a new, untrained bridge on the embedding's device;
    returns the bridge. The model's own weights are untouched."""
    inner = model.model
    if type(inner) not in _LOOPED_CLASSES:
        raise TypeError(
            f"install_loop takes a stock {' or '.join(c.__name__ for c in _LOOPED_CLASSES)}, not {type(inner).__name__}"
        )
    spec.validate(model.config)
    bridge = LoopBridge(spec, model.config).to(inner.embed_tokens.weight.device)
    inner.__class__ = _LOOPED_CLASSES[type(inner)]
    inner.loop_spec = spec
    inner.loop = bridge
    inner.pass_layers = nn.ModuleList(
        nn.ModuleList(
            _adapted_layer(inner.layers[spec.start + offset], adapters) for offset, adapters in enumerate(layers)
        )
        for layers in bridge.adapters
    )
    return bridge


def set_loop_passes(model: PreTrainedModel, passes: int) -> None:
    spec = model.model.loop_spec
    spec.passes = passes
    spec.validate(model.config)


def save_loop(model: PreTrainedModel, directory: str | Path) -> None:
    """Writes the loop's spec and its bridge's weights (fp32) into directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SPEC_FILE).write_text(json.dumps(asdict(model.model.loop_spec), indent=1))
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.model.loop.state_dict().items()}
    save_file(state, directory / BRIDGE_FILE)


def load_loop(model: PreTrainedModel, directory: str | Path, passes: int | None = None) -> LoopBridge:
    """Installs the loop saved in directory on a stock GPT-OSS or SmolLM3, at `passes` when given; raises on a bridge file whose
    keys or shapes differ from the spec's."""
    spec, state = read_loop(directory, passes, device=str(model.model.embed_tokens.weight.device))
    bridge = install_loop(model, spec)
    bridge.load_state_dict(state, strict=True)
    return bridge
