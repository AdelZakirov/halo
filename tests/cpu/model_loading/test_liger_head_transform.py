#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``. The kernel is
Triton-only, so torch computes the same contraction here (``torch_fused_linear_cross_entropy``)."""

import inspect
import types

import pytest
import torch
import torch.nn as nn
from liger_kernel.backends import available_impls
from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.kernels.logprobs import logit_chunk_rows
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.fused_linear_cross_entropy import torch_fused_linear_cross_entropy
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


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "_fused_linear_cross_entropy", torch_fused_linear_cross_entropy)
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


@pytest.mark.parametrize("kept", [29, 32], ids=["cut", "whole"])
def test_the_options_reach_ligers_autograd_function_in_its_order(kept, monkeypatch):
    """The call hands Liger's function its options positionally, the chunk implementation between the functional's
    options and its chunk budget; a reordering in Liger would move a value onto another option."""
    calls = []

    class Recorder:
        @staticmethod
        def apply(*args):
            calls.append(args)
            return None, None, None, None

    monkeypatch.setattr(cross_entropy, "LigerFusedLinearCrossEntropyFunction", Recorder)
    hidden, weight, targets = torch.randn(4, 16), torch.randn(32, 16), torch.randint(0, kept, (4,))
    cross_entropy._fused_linear_cross_entropy(
        hidden,
        weight,
        targets,
        None,
        kept,
        reduction="sum",
        softcap=3.0,
        chunk_mem_const=7,
        return_token_accuracy=True,
    )
    (args,) = calls
    bound = inspect.signature(LigerFusedLinearCrossEntropyFunction.forward).bind(None, *args).arguments
    assert bound["_input"] is hidden and bound["weight"] is weight and bound["target"] is targets
    assert (bound["reduction"], bound["softcap"], bound["chunk_mem_const"]) == ("sum", 3.0, 7)
    assert bound["return_token_accuracy"] and not bound["return_predicted_tokens"]
    assert bound["ce_impl"] == (cross_entropy._kept_columns_implementation(kept) if kept < 32 else None)


def test_the_kept_columns_implementation_is_never_auto_selected():
    """Liger's registry is process-wide: ranked anywhere but last, it would take every other caller's chunks."""
    name = cross_entropy._kept_columns_implementation(29)
    order = available_impls(cross_entropy.CHUNK_CROSS_ENTROPY_OP)
    assert order[-1] == name and order[0] != name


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

    def recorder(hidden, weight, *args, chunk_mem_const, **kwargs):
        budgets.append((weight.shape[0], chunk_mem_const))
        return None, None, None, None

    monkeypatch.setattr(cross_entropy, "_fused_linear_cross_entropy", recorder)
    head = nn.Linear(width, vocab, bias=False, device="meta")
    hidden, targets = torch.empty(rows, width, device="meta"), torch.empty(rows, dtype=torch.long, device="meta")
    cross_entropy.fused_head_ce_sum(head, HeadTransform(softcap=30.0), hidden, targets)
    ((head_rows, budget),) = budgets
    chunk = _liger_chunk_rows(rows, head_rows, width, budget)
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
    monkeypatch.setattr(cross_entropy, "_fused_linear_cross_entropy", torch_fused_linear_cross_entropy)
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


@pytest.mark.parametrize("model_type", INKLING2_FAMILIES)
def test_the_fused_loss_scores_the_supervised_rows_alone(model_type, monkeypatch):
    """Ignored labels at a row's start, mid-row and at its end reach the loss as the supervised rows alone, at the
    native head's loss and gradients; a batch with no supervised row reaches it whole."""
    model = _tiny_inkling2(model_type, monkeypatch)
    rows = []

    def recording(hidden, *args, **kwargs):
        rows.append(hidden.shape[0])
        return torch_fused_linear_cross_entropy(hidden, *args, **kwargs)

    monkeypatch.setattr(cross_entropy, "_fused_linear_cross_entropy", recording)
    input_ids, labels = _batch(model)
    labels[0, 7:9] = -100
    labels[1, -1] = -100
    native, native_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, forward=type(model).forward)
    fused, fused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels)
    _assert_same_loss_and_grads(fused, fused_grads, native, native_grads)
    assert rows == [int((labels[:, 1:] != -100).sum())]

    rows.clear()
    with torch.no_grad():
        model(input_ids=input_ids, labels=torch.full_like(labels, -100))
    assert rows == [labels.numel()]


def test_the_supervised_rows_are_counted_before_the_body(monkeypatch):
    """The count reads on the host: after the body it would wait for the body's whole forward."""
    model = _tiny_inkling2("inkling2_loop_text", monkeypatch)
    calls = []
    count, body = cross_entropy._supervised_targets, cross_entropy.run_body
    monkeypatch.setattr(cross_entropy, "_supervised_targets", lambda *args: calls.append("count") or count(*args))
    monkeypatch.setattr(
        cross_entropy, "run_body", lambda *args, **kwargs: calls.append("body") or body(*args, **kwargs)
    )
    input_ids, labels = _batch(model)
    with torch.no_grad():
        model(input_ids=input_ids, labels=labels)
    assert calls == ["count", "body"]


# Off a multiple of 8, as Inkling-2-Mini's 200,058-row head is.
UNALIGNED_VOCAB = 500


def test_an_unaligned_head_is_padded_to_a_multiple_of_eight(monkeypatch):
    """A 500-row trainable head reaches the fused loss as 504 rows, four of them zero, whose columns score
    ``PADDED_COLUMN_LOGIT``, at the loss and gradients of the native head; scoring them as their rows give, the
    negative control, puts the zero rows in the softmax. At the default init the logits sit near zero, so an unmasked
    zero row scores about what a real one does."""
    torch.manual_seed(0)
    model_type = "inkling2_loop_text"
    model = tiny_family_model(INKLING2_FAMILIES[model_type], overrides={"vocab_size": UNALIGNED_VOCAB}).train()
    assert model.lm_head.weight.shape[0] == UNALIGNED_VOCAB
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    calls = []

    def recording(hidden, weight, targets, bias, kept, **options):
        calls.append((weight.detach().clone(), bias, kept))
        return torch_fused_linear_cross_entropy(hidden, weight, targets, bias, kept, **options)

    monkeypatch.setattr(cross_entropy, "_fused_linear_cross_entropy", recording)
    input_ids, labels = _batch(model)
    native, native_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, forward=type(model).forward)
    fused, fused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels)
    _assert_same_loss_and_grads(fused, fused_grads, native, native_grads)
    [(weight, bias, kept)] = calls
    assert weight.shape[0] == 504 and torch.equal(weight[:UNALIGNED_VOCAB], model.lm_head.weight.detach())
    assert not weight[UNALIGNED_VOCAB:].any() and bias is None and kept == UNALIGNED_VOCAB

    def unmasked(hidden, weight, targets, bias, kept, **options):
        return torch_fused_linear_cross_entropy(hidden, weight, targets, bias, weight.shape[0], **options)

    monkeypatch.setattr(cross_entropy, "_fused_linear_cross_entropy", unmasked)
    with torch.no_grad():
        unmasked_loss = model(input_ids=input_ids, labels=labels).loss
    assert (unmasked_loss - native.loss).abs() > 1e-4 * native.loss, "the zero rows changed nothing unmasked"


def _frozen_head(rows: int) -> torch.Tensor:
    return torch.randn(rows, 16, generator=torch.Generator().manual_seed(0))


def test_the_chunk_kernel_scores_every_aligned_column(monkeypatch):
    """Liger's kernel gets all eight columns, the three past the cut at ``PADDED_COLUMN_LOGIT``, where it writes a zero
    gradient itself: over the five kept alone, a count off a multiple of 16, it ran three times slower."""
    seen = []

    def kernel(op, logits, *args, impl, mode):
        seen.append((op, impl, logits.shape[1], logits[:, :5].clone(), logits[:, 5:].clone()))
        return "result"

    monkeypatch.setattr(cross_entropy, "dispatch", kernel)
    logits = torch.randn(4, 8)
    kept_logits = logits[:, :5].clone()
    assert cross_entropy._kept_columns_cross_entropy(5, logits, "targets") == "result"
    [(op, impl, columns, kept, tail)] = seen
    assert (op, impl, columns) == (cross_entropy.CHUNK_CROSS_ENTROPY_OP, cross_entropy.TRITON_CHUNK_CROSS_ENTROPY, 8)
    assert torch.equal(kept, kept_logits) and (tail == cross_entropy.PADDED_COLUMN_LOGIT).all()


def test_label_smoothing_over_a_vocabulary_cut_is_refused(monkeypatch):
    """Smoothing would spread mass over the columns past the cut; on a whole head it reaches Liger unchanged."""
    monkeypatch.setattr(
        cross_entropy, "LigerFusedLinearCrossEntropyFunction", types.SimpleNamespace(apply=lambda *args: args)
    )
    hidden, weight, targets = torch.randn(4, 16), torch.randn(32, 16), torch.randint(0, 29, (4,))
    with pytest.raises(ValueError, match="label_smoothing spreads its mass"):
        cross_entropy._fused_linear_cross_entropy(hidden, weight, targets, None, 29, label_smoothing=0.1)
    assert cross_entropy._fused_linear_cross_entropy(hidden, weight, targets, None, 32, label_smoothing=0.1)


@pytest.mark.parametrize(("softcap", "rows"), [(None, 504), (20.0, 504), (19.9, UNALIGNED_VOCAB)])
def test_a_small_softcap_keeps_the_head_unaligned(softcap, rows):
    """Under a softcap below ``ALIGNED_HEAD_MIN_SOFTCAP`` a column past the cut, scoring ``-softcap``, would take a
    share of the softmax fp32 resolves, so the head keeps its kept rows alone."""
    transform = HeadTransform(vocab_size=UNALIGNED_VOCAB, softcap=softcap)
    weight, _, kept = cross_entropy._aligned_head(transform, _frozen_head(512), None)
    assert (weight.shape[0], kept) == (rows, UNALIGNED_VOCAB)


def test_a_frozen_head_lends_its_own_rows_past_the_cut():
    """A 512-row frozen head cut to 500 reaches the loss as its own first 504 rows, without a copy; a non-finite row
    among the four takes zero rows instead until a write makes it finite, and a head that ends at 504 rows is whole."""
    transform = HeadTransform(vocab_size=UNALIGNED_VOCAB)
    head = _frozen_head(512)
    weight, bias, kept = cross_entropy._aligned_head(transform, head, None)
    assert (weight.shape[0], kept, bias) == (504, UNALIGNED_VOCAB, None)
    assert weight.data_ptr() == head.data_ptr()

    head[502, 3] = float("nan")
    weight, _, _ = cross_entropy._aligned_head(transform, head, None)
    assert weight.data_ptr() != head.data_ptr() and not weight[UNALIGNED_VOCAB:].any()
    assert torch.equal(weight[:UNALIGNED_VOCAB], head[:UNALIGNED_VOCAB])

    head[502, 3] = 0.0
    assert cross_entropy._aligned_head(transform, head, None)[0].data_ptr() == head.data_ptr()
    whole = _frozen_head(504)
    assert cross_entropy._aligned_head(transform, whole, None)[0] is whole


def test_a_trainable_head_takes_zero_rows_past_the_cut():
    """Its rows past the cut would move under the optimizer, so no read of them on the host holds."""
    head = _frozen_head(512).requires_grad_()
    weight, _, kept = cross_entropy._aligned_head(HeadTransform(vocab_size=UNALIGNED_VOCAB), head, None)
    assert weight.data_ptr() != head.data_ptr() and kept == UNALIGNED_VOCAB
    assert weight.shape[0] == 504 and not weight[UNALIGNED_VOCAB:].any()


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
