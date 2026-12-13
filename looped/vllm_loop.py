"""The looped gpt-oss and SmolLM3 in vLLM: layers [start, end) run `passes` times a forward through the bridge of
looped.bridge, read from the loop directory the config's `loop_dir` names (`loop_passes` overrides the spec's passes).
Each later pass's block layers attend through Attention layers of their own, named past the last layer as the HF model
numbers its cache slots, so vLLM pages a KV cache for every layer call. SmolLM3 runs on vLLM's Llama layers, with
rotary embedding skipped on the layers its config marks. register_looped_models puts the classes under vLLM's
GptOssForCausalLM and SmolLM3ForCausalLM names; a config without `loop_dir` then runs the stock model."""

import torch
from torch import nn
from vllm import ModelRegistry
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.gpt_oss import GptOssForCausalLM, GptOssModel, OAIAttention, TransformerBlock
from vllm.model_executor.models.llama import LlamaAttention, LlamaDecoderLayer, LlamaForCausalLM, LlamaModel
from vllm.model_executor.models.utils import maybe_prefix

from looped.bridge import LoopBridge, LoopSpec, read_loop


def _find_spec(config) -> LoopSpec | None:
    directory = getattr(config, "loop_dir", None)
    if directory is None:
        return None
    spec, _ = read_loop(directory, getattr(config, "loop_passes", None))
    spec.validate(config)
    return spec


def _pass_slot(config, spec: LoopSpec, layer_idx: int, pass_index: int) -> int:
    return config.num_hidden_layers + (pass_index - 1) * spec.block_length + layer_idx - spec.start


def _adapted_qkv(qkv: torch.Tensor, hidden_states: torch.Tensor, adapters) -> torch.Tensor:
    if adapters is None:
        return qkv
    return qkv + torch.cat([adapters[name](hidden_states) for name in ("q", "k", "v")], dim=-1)


def _pass_adapters(attention, pass_index: int):
    return attention.pass_adapters[pass_index - 1] if 0 < pass_index <= len(attention.pass_adapters) else None


def _install_bridge(model, attention_of) -> None:
    """Builds the model's bridge from its loop spec and hands each block layer's attention its per-pass adapters."""
    if get_pp_group().world_size > 1 or get_tensor_model_parallel_world_size() > 1:
        raise ValueError(
            "the looped model runs on one GPU a replica: its block spans one pipeline stage, and its adapters update "
            "whole, unsharded projections"
        )
    model.loop = LoopBridge(model.loop_spec, model.config)
    for offset in range(model.loop_spec.block_length):
        attention = attention_of(model.layers[model.loop_spec.start + offset])
        attention.pass_adapters = [layers[offset] for layers in model.loop.adapters]


def _looped_forward(model, x: torch.Tensor, run_layer) -> torch.Tensor:
    """The looped decoder stack from embeddings to the final norm; run_layer(index, x, residual, pass_index) runs one
    decoder layer in vLLM's fused-residual form."""
    spec = model.loop_spec
    residual = None
    for index in range(spec.start):
        x, residual = run_layer(index, x, residual, 0)
    block_input = x if residual is None else x + residual
    for index in range(spec.start, spec.end):
        x, residual = run_layer(index, x, residual, 0)
    hidden = x + residual
    for pass_index in range(1, spec.passes):
        output, residual = model.loop.pass_input(pass_index, block_input, hidden), None
        for index in range(spec.start, spec.end):
            output, residual = run_layer(index, output, residual, pass_index)
        hidden = model.loop.merge(hidden, output + residual)
    x, residual = hidden, None
    for index in range(spec.end, model.config.num_hidden_layers):
        x, residual = run_layer(index, x, residual, 0)
    x, _ = model.norm(x, residual)
    return x


def _load_bridge(causal_lm, loaded: set[str]) -> set[str]:
    if causal_lm.model.loop_spec is None:
        return loaded
    _, state = read_loop(causal_lm.config.loop_dir, device=str(causal_lm.model.loop.gate.device))
    causal_lm.model.loop.load_state_dict(state, strict=True)
    return loaded | {f"model.loop.{name}" for name in state}


class LoopedOAIAttention(OAIAttention):
    """OAIAttention that holds one more Attention for each later pass of a looped layer: same projections, own cache.
    `pass_adapters[p]` (set by LoopedGptOssModel, the bridge's modules) updates the projections on later pass p + 1."""

    def __init__(self, config, quant_config=None, cache_config=None, prefix: str = ""):
        super().__init__(config, quant_config=quant_config, cache_config=cache_config, prefix=prefix)
        self.pass_attn = nn.ModuleList()
        self.pass_adapters: list[nn.ModuleDict] = []
        spec = _find_spec(config)
        if spec is None or not spec.start <= self.layer_idx < spec.end:
            return
        for pass_index in range(1, spec.passes):
            slot = _pass_slot(config, spec, self.layer_idx, pass_index)
            self.pass_attn.append(
                self._build_attention(
                    config=config,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=prefix.replace(f"layers.{self.layer_idx}.", f"layers.{slot}."),
                )
            )

    def forward(self, hidden_states: torch.Tensor, positions: torch.Tensor, pass_index: int = 0) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        adapters = _pass_adapters(self, pass_index)
        qkv = _adapted_qkv(qkv, hidden_states, adapters)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attention = self.attn if pass_index == 0 else self.pass_attn[pass_index - 1]
        attended = attention(q, k, v)
        output, _ = self.o_proj(attended)
        if adapters is not None:
            output = output + adapters["o"](attended)
        return output


class LoopedTransformerBlock(TransformerBlock):
    attention_cls = LoopedOAIAttention

    def forward(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, residual: torch.Tensor | None, pass_index: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.attn(hidden_states, positions, pass_index)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class LoopedGptOssModel(GptOssModel):
    block_cls = LoopedTransformerBlock

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.loop_spec = _find_spec(self.config)
        if self.loop_spec is None:
            return
        _install_bridge(self, lambda layer: layer.attn)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        spec = self.loop_spec
        if spec is None or spec.passes == 1:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        x = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        return _looped_forward(
            self, x, lambda index, h, residual, pass_index: self.layers[index](h, positions, residual, pass_index)
        )


class LoopedGptOssForCausalLM(GptOssForCausalLM):
    def __init__(self, vllm_config, prefix: str = ""):
        # GptOssForCausalLM.__init__ builds a stock GptOssModel, whose attention layers would claim the same names.
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.model = LoopedGptOssModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            self.config.vocab_size, self.config.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def load_weights(self, weights) -> set[str]:
        return _load_bridge(self, super().load_weights(weights))


class LoopedSmolLM3Attention(LlamaAttention):
    """LlamaAttention with SmolLM3's per-layer rotary switch, and one more Attention for each later pass of a looped
    layer: same projections, own cache. `pass_adapters[p]` updates the projections on later pass p + 1."""

    def __init__(self, config, *args, prefix: str = "", **kwargs):
        super().__init__(config, *args, prefix=prefix, **kwargs)
        self.layer_idx = int(prefix.split("layers.")[1].split(".")[0])
        self.use_rope = bool(config.no_rope_layers[self.layer_idx])
        self.pass_attn = nn.ModuleList()
        self.pass_adapters: list[nn.ModuleDict] = []
        spec = _find_spec(config)
        if spec is None or not spec.start <= self.layer_idx < spec.end:
            return
        for pass_index in range(1, spec.passes):
            slot = _pass_slot(config, spec, self.layer_idx, pass_index)
            self.pass_attn.append(
                type(self.attn)(
                    self.num_heads,
                    self.head_dim,
                    self.scaling,
                    num_kv_heads=self.num_kv_heads,
                    cache_config=kwargs.get("cache_config"),
                    quant_config=kwargs.get("quant_config"),
                    prefix=prefix.replace(f"layers.{self.layer_idx}.", f"layers.{slot}.") + ".attn",
                )
            )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, pass_index: int = 0) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        adapters = _pass_adapters(self, pass_index)
        qkv = _adapted_qkv(qkv, hidden_states, adapters)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.use_rope:
            q, k = self.rotary_emb(positions, q, k)
        attention = self.attn if pass_index == 0 else self.pass_attn[pass_index - 1]
        attended = attention(q, k, v)
        output, _ = self.o_proj(attended)
        if adapters is not None:
            output = output + adapters["o"](attended)
        return output


class LoopedSmolLM3DecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config, prefix: str = "", config=None):
        super().__init__(vllm_config, prefix=prefix, config=config, attn_layer_type=LoopedSmolLM3Attention)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None, pass_index: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, pass_index)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class LoopedSmolLM3Model(LlamaModel):
    def __init__(self, *, vllm_config, prefix: str = "", layer_type=LoopedSmolLM3DecoderLayer):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)
        self.loop_spec = _find_spec(self.config)
        if self.loop_spec is not None:
            _install_bridge(self, lambda layer: layer.self_attn)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **extra_layer_kwargs,
    ) -> torch.Tensor:
        spec = self.loop_spec
        if spec is None or spec.passes == 1:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **extra_layer_kwargs)
        x = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        return _looped_forward(
            self, x, lambda index, h, residual, pass_index: self.layers[index](positions, h, residual, pass_index)
        )


class LoopedSmolLM3ForCausalLM(LlamaForCausalLM):
    def _init_model(self, vllm_config, prefix: str = "", layer_type=LoopedSmolLM3DecoderLayer):
        return LoopedSmolLM3Model(vllm_config=vllm_config, prefix=prefix, layer_type=LoopedSmolLM3DecoderLayer)

    def load_weights(self, weights) -> set[str]:
        return _load_bridge(self, super().load_weights(weights))


def register_looped_models() -> None:
    """Serves GptOssForCausalLM and SmolLM3ForCausalLM checkpoints with their looped classes in this process."""
    ModelRegistry.register_model("GptOssForCausalLM", LoopedGptOssForCausalLM)
    ModelRegistry.register_model("SmolLM3ForCausalLM", LoopedSmolLM3ForCausalLM)
