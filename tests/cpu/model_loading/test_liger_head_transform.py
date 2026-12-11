#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``. The kernel is
Triton-only, so torch computes the same contraction here."""

import inspect
import types

import pytest
import torch
import torch.nn as nn
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.kernels.logprobs import logit_chunk_rows
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}
# Inkling 2 and Inkling-2-Mini, each as its text model and as the composite whose own forward runs the head.
INKLING2_FAMILIES = {
    model_type: {**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[model_type]
    for model_type in ("inkling2_text", "inkling2", "inkling2_loop_text", "inkling2_loop")
}
# Wide enough that the head's logits reach the release's softcap (30): a dropped cap moves the loss well past rounding.
INKLING2_HEAD_INIT_STD = 2.0


def _torch_fused_loss(
    hidden_states,
    lm_head_weight,
    labels,
    hidden_size,
    shift_labels=None,
    final_logit_softcapping=None,
    bias=None,
    *,
    chunk_mem_const,
    **kwargs,
):
    """``LigerForCausalLMLoss``'s contraction on any device: its kernel softcaps the logits in fp32. It requires the
    chunk budget, which only sizes the kernel's loop."""
    logits = torch.nn.functional.linear(hidden_states.reshape(-1, hidden_size), lm_head_weight, bias).float()
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.get_output_embeddings().out_features, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def _loss_and_grads(model, forward=None, **inputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The output and every parameter's gradient, through ``forward`` (unbound) when given, else the instance's."""
    model.zero_grad(set_to_none=True)
    output = model(**inputs) if forward is None else forward(model, **inputs)
    output.loss.backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return output, grads


def _assert_same_loss_and_grads(fused, fused_grads, reference, reference_grads) -> None:
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, reference.loss)
    assert fused_grads.keys() == reference_grads.keys()
    for name, grad in fused_grads.items():
        torch.testing.assert_close(grad, reference_grads[name], msg=lambda message, name=name: f"{name}: {message}")


def test_the_softcap_reaches_ligers_kernel_under_the_name_it_takes():
    """The stand-in above reads the keyword the call passes; the real loss must declare it, or its ``**kwargs`` would
    swallow the softcap."""
    assert "final_logit_softcapping" in inspect.signature(LigerForCausalLMLoss).parameters


def test_the_chunk_budget_and_the_bias_reach_ligers_kernel():
    """``LigerForCausalLMLoss`` drops every keyword its functional does not declare."""
    parameters = inspect.signature(liger_fused_linear_cross_entropy).parameters
    assert "chunk_mem_const" in parameters and "bias" in parameters


def _liger_chunk_rows(rows: int, vocab: int, width: int, chunk_mem_const: int) -> int:
    """The rows of each chunk Liger's ``fused_linear_cross_entropy_forward`` contracts at a time."""
    per_chunk = -(-rows // -(-vocab // (chunk_mem_const * width)))
    return min(1 << (per_chunk - 1).bit_length(), rows)


@pytest.mark.parametrize("rows", [1024, 8192, 65536])
def test_fused_chunks_hold_about_logit_chunk_rows(rows, monkeypatch):
    """On Inkling-2-Mini's head Liger's default cuts every call into 64 chunks whatever its rows, each reading the
    whole head twice; the call sizes them to about ``logit_chunk_rows`` instead, under twice its logits."""
    vocab, width = 200_058, 2_304
    budgets = []

    def recorder(*args, chunk_mem_const, **kwargs):
        budgets.append(chunk_mem_const)
        return types.SimpleNamespace(loss=None, predicted_tokens=None)

    monkeypatch.setattr(cross_entropy, "liger_fused_linear_cross_entropy", recorder)
    head = nn.Linear(width, vocab, bias=False, device="meta")
    hidden, targets = torch.empty(rows, width, device="meta"), torch.empty(rows, dtype=torch.long, device="meta")
    cross_entropy.fused_head_ce_sum(head, HeadTransform(softcap=30.0), hidden, targets)
    chunk = _liger_chunk_rows(rows, vocab, width, *budgets)
    assert -(-rows // chunk) <= -(-rows // logit_chunk_rows(vocab))
    assert chunk < 2 * logit_chunk_rows(vocab)


def test_fused_loss_trains_a_vocabulary_cut(monkeypatch):
    """Against the same forward's unfused branch, which slices the logits: a cut the fused branch skipped would put the
    dropped rows in the softmax."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    kept = model.config.vocab_size // 2
    truncating = types.SimpleNamespace(transform=lambda config: HeadTransform(vocab_size=kept))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: truncating)
    input_ids, labels = _batch(model)
    labels = torch.where(labels == -100, labels, labels % kept)
    fused, fused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels)
    unfused, unfused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, skip_logits=False)
    assert unfused.logits.shape[-1] == kept
    _assert_same_loss_and_grads(fused, fused_grads, unfused, unfused_grads)


def _tiny_inkling2(model_type: str, monkeypatch, dtype: torch.dtype = torch.float32):
    """The tiny model with its head widened to the softcap and the family's fused loss bound to the instance."""
    torch.manual_seed(0)
    model = tiny_family_model(INKLING2_FAMILIES[model_type]).to(dtype).train()
    with torch.no_grad():
        model.lm_head.weight.normal_(std=INKLING2_HEAD_INIT_STD)
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


@pytest.mark.parametrize("model_type", INKLING2_FAMILIES)
def test_inklings_fused_loss_is_its_softcapped_heads_loss(model_type, monkeypatch):
    model = _tiny_inkling2(model_type, monkeypatch)
    input_ids, labels = _batch(model)
    native, native_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, forward=type(model).forward)
    fused, fused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels)
    _assert_same_loss_and_grads(fused, fused_grads, native, native_grads)

    uncapped = types.SimpleNamespace(transform=lambda config: HeadTransform())
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: uncapped)
    with torch.no_grad():
        dropped = model(input_ids=input_ids, labels=labels)
    assert (dropped.loss - native.loss).abs() > 1e-2 * native.loss, "the head never reaches its softcap here"


# Off a multiple of 8, as Inkling-2-Mini's 200,058-row head is.
UNALIGNED_VOCAB = 500


def test_an_unaligned_head_is_padded_to_a_multiple_of_eight(monkeypatch):
    """A 500-row head reaches the fused loss as 504 rows, the four zero rows masked by the bias, at the loss and
    gradients of the native head; the same rows with the bias dropped, the negative control, enter the softmax. At the
    default init the logits sit near zero, so an unmasked zero row scores about what a real one does."""
    torch.manual_seed(0)
    model_type = "inkling2_loop_text"
    model = tiny_family_model(INKLING2_FAMILIES[model_type], overrides={"vocab_size": UNALIGNED_VOCAB}).train()
    assert model.lm_head.weight.shape[0] == UNALIGNED_VOCAB
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    calls = []

    def recording(*args, **kwargs):
        calls.append((kwargs["lm_head_weight"].detach().clone(), kwargs["bias"]))
        return _torch_fused_loss(*args, **kwargs)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recording)
    input_ids, labels = _batch(model)
    native, native_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, forward=type(model).forward)
    fused, fused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels)
    _assert_same_loss_and_grads(fused, fused_grads, native, native_grads)
    [(weight, bias)] = calls
    assert weight.shape[0] == 504 and torch.equal(weight[:UNALIGNED_VOCAB], model.lm_head.weight.detach())
    assert not weight[UNALIGNED_VOCAB:].any()
    assert not bias[:UNALIGNED_VOCAB].any() and (bias[UNALIGNED_VOCAB:] == cross_entropy.PADDED_ROW_BIAS).all()

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", lambda *a, bias, **k: _torch_fused_loss(*a, **k))
    with torch.no_grad():
        unmasked = model(input_ids=input_ids, labels=labels)
    assert (unmasked.loss - native.loss).abs() > 1e-4 * native.loss, "the zero rows changed nothing unmasked"


@pytest.mark.parametrize("model_type", INKLING2_FAMILIES)
def test_inklings_unfused_logits_are_its_heads_bit_for_bit(model_type, monkeypatch):
    """Its head softcaps the fp32 logits, which a forward with no labels (eval, RL scoring) must return unchanged: a
    softcap before the cast rounds them in bf16."""
    model = _tiny_inkling2(model_type, monkeypatch, torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
