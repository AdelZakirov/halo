"""A one-GPU adapter run's frozen bf16 experts traded mid-run for the release's own packed banks, and back. The banks
decode to the weights transformers' dequantizing load gave the run bit for bit, the model computes as before, an unpack
restores every parameter bit for bit, and a run the trade does not fit is refused with every reason."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.checkpoint.weights_source import LOADED_WEIGHTS_FROM_ATTR
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.model_loading.parallel import packed_experts
from halo.model_loading.parallel.packed_experts import PackedExpertSwap, build_packed_expert_swap
from halo.models.moe.family_specs import INKLING2_LOOP
from tests.common.inkling2 import TINY_INKLING2_LOOP_MXFP8_LAYERS, TINY_INKLING2_LOOP_TEXT, write_tiny_inkling2_release
from tests.common.parallelism import single_process_ep_config

SLOTS = INKLING2_LOOP.frozen_expert_slots
_RELEASE_KEY = "model.llm.layers.{layer}.mlp.experts.{proj}"
_PROJECTIONS = {"gate_up_proj": "w13_weight", "down_proj": "w2_weight"}
_UNPACKED = SimpleNamespace(
    lowp=SimpleNamespace(enabled=False, apply_moe_experts=False), merge_expert_lora_on_save=False
)


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> str:
    """The tiny Mini release, each NVFP4 amax scaled off bf16 and off a power of two, as the shipped release's is: the
    power-of-two global Halo's quantizer writes decodes alike in every order and at every amax precision."""
    root = tmp_path_factory.mktemp("inkling2_loop_release")
    write_tiny_inkling2_release(str(root / "release"), str(root / "reference"), loop=True)
    weights_path = root / "release" / "model.safetensors"
    tensors = load_file(weights_path)
    generator = torch.Generator().manual_seed(3)
    for key in [key for key in tensors if key.endswith("_amax")]:
        tensors[key] = tensors[key] * (1 + torch.rand(tensors[key].shape, generator=generator) * 0.5)
    save_file(tensors, weights_path, metadata={"format": "pt"})
    return str(root / "release")


def _ep_model(release: str):
    """The release as the one-GPU row holds it: transformers' dequantizing bf16 load, EP layers over its experts."""
    model = Inkling2LoopForConditionalGeneration.from_pretrained(release, dtype=torch.bfloat16)
    apply_ep_layers(model, single_process_ep_config(experts_fsdp_managed=False))
    return model


def _adapter_model(release: str):
    """The row's adapter run: attention LoRA, every base weight frozen."""
    return get_peft_model(_ep_model(release), LoraConfig(r=2, target_modules=["q_proj.linear", "o_proj.linear"]))


def _layers(model) -> list:
    return [layer for _, layer in named_ep_layers(model)]


def _expert_params(model) -> dict[tuple[int, str], torch.Tensor]:
    return {
        (index, slot.weight): getattr(layer, slot.weight).detach().clone()
        for index, layer in enumerate(_layers(model))
        for slot in SLOTS
    }


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16)


def _logits(model) -> torch.Tensor:
    ids = torch.randint(0, 500, (2, 12), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


def test_packing_keeps_every_expert_weight_bit_for_bit_and_unpacking_restores_the_parameters(release):
    model = _adapter_model(release)
    loaded, before = _expert_params(model), _logits(model)
    layers = _layers(model)
    assert len(layers) == TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]

    swap = PackedExpertSwap(release)
    swap.pack(model)
    assert swap.packed == layers
    for index, layer in enumerate(layers):
        assert layer.has_frozen_banks
        for slot in SLOTS:
            assert slot.weight not in layer._parameters
            bank = layer.build_frozen_bank(slot.weight)
            assert bank.quant_format == ("mxfp8" if index in TINY_INKLING2_LOOP_MXFP8_LAYERS else "nvfp4")
            decoded = bank.dequantize_linear().transpose(1, 2)
            assert torch.equal(_bits(decoded), _bits(loaded[index, slot.weight])), (index, slot.weight)
    packed = _logits(model)
    assert before.abs().max() > 0
    torch.testing.assert_close(packed, before, rtol=1e-2, atol=1e-2)

    swap.unpack()
    assert swap.packed == []
    for index, layer in enumerate(layers):
        assert not layer.has_frozen_banks
        assert not any(name.endswith(("_frozen_data", "_frozen_scales", "_frozen_global")) for name in layer._buffers)
        for slot in SLOTS:
            param = layer._parameters[slot.weight]
            original = loaded[index, slot.weight]
            assert not param.requires_grad and param.is_contiguous() and param.shape == original.shape
            assert torch.equal(_bits(param), _bits(original)), (index, slot.weight)
    assert torch.equal(_logits(model), before)


def test_a_bank_of_the_stored_amax_or_the_release_order_decodes_to_other_weights(release):
    """The premise: transformers' bf16 load rounds the amax to bf16 and multiplies the global last, so a bank built
    from the stored fp32 amax, or in the release's order, misses the loaded weights on some NVFP4 layer."""
    model = _adapter_model(release)
    loaded = _expert_params(model)
    PackedExpertSwap(release).pack(model)
    with safe_open(os.path.join(release, "model.safetensors"), framework="pt") as handle:
        stored = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118 - not a mapping
    stored_amax_misses = release_order_misses = 0
    for index, layer in enumerate(_layers(model)):
        if index in TINY_INKLING2_LOOP_MXFP8_LAYERS:
            continue
        for name, proj in _PROJECTIONS.items():
            bank = layer.build_frozen_bank(name)
            key = _RELEASE_KEY.format(layer=index, proj=proj)
            fp32_global = stored[f"{key}_amax"].float() / stored[f"{key}_outer_scale_denominator"].float()
            variants = {
                "stored_amax": FrozenExpertBank("nvfp4", bank.data, bank.scales, fp32_global, global_scale_last=True),
                "release_order": FrozenExpertBank("nvfp4", bank.data, bank.scales, bank.global_scale),
            }
            weight = _bits(loaded[index, name])
            misses = {
                label: not torch.equal(_bits(variant.dequantize_linear().transpose(1, 2)), weight)
                for label, variant in variants.items()
            }
            stored_amax_misses += misses["stored_amax"]
            release_order_misses += misses["release_order"]
    assert stored_amax_misses and release_order_misses


def test_a_weight_the_release_does_not_decode_to_is_refused_and_kept(release):
    model = _adapter_model(release)
    layer = _layers(model)[0]
    weight = layer.gate_up_proj
    with torch.no_grad():
        _bits(weight).view(-1)[7] += 1  # one ulp off on one element
    perturbed = weight.detach().clone()
    with pytest.raises(ValueError, match="bit for bit"):
        PackedExpertSwap(release).pack(model)
    assert not layer.has_frozen_banks
    assert torch.equal(_bits(layer.gate_up_proj), _bits(perturbed))


def test_a_trainable_expert_weight_is_refused(release):
    model = _adapter_model(release)
    _layers(model)[0].down_proj.requires_grad_(True)
    with pytest.raises(ValueError, match="only frozen bf16 expert parameters"):
        PackedExpertSwap(release).pack(model)


def test_a_model_without_adapters_is_refused_before_any_trade(release):
    model = _ep_model(release)
    with pytest.raises(ValueError, match="use_peft"):
        PackedExpertSwap(release).pack(model)
    assert not any(layer.has_frozen_banks for layer in _layers(model))


def test_the_swap_reads_the_release_the_weights_came_from(release):
    swap = build_packed_expert_swap(_adapter_model(release), _UNPACKED)
    assert swap.source_dir == os.path.abspath(release)


def test_a_run_the_swap_does_not_fit_is_refused_with_every_reason(release, monkeypatch):
    model = Inkling2LoopForConditionalGeneration.from_pretrained(release, dtype=torch.bfloat16)
    setattr(model, LOADED_WEIGHTS_FROM_ATTR, None)
    monkeypatch.setattr(packed_experts, "get_global_world_size", lambda: 2)
    unfit = SimpleNamespace(lowp=SimpleNamespace(enabled=True, apply_moe_experts=True), merge_expert_lora_on_save=True)
    with pytest.raises(ValueError) as refusal:
        build_packed_expert_swap(model, unfit)
    message = str(refusal.value)
    for reason in ("this run has 2", "lowp", "merge_expert_lora_on_save", "no EP layer", "init_from_scratch"):
        assert reason in message, reason


def test_experts_packed_from_the_load_are_refused(release):
    model = _adapter_model(release)
    PackedExpertSwap(release).pack(model)
    with pytest.raises(ValueError, match="packed already"):
        build_packed_expert_swap(model, _UNPACKED)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
