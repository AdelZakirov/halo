#!/usr/bin/env python
"""``HALO_INKLING2_MESSAGE_RECOMPUTE`` on a tiny Inkling-2-Mini under reentrant checkpointing: a checkpointed looped
layer's checkpoint saves its messages as the read that made them, so none outlives the forward, while an unchecked
looped layer still holds its own; the step keeps its loss and every gradient bit for bit either way."""

from __future__ import annotations

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families.inkling2 import apply_inkling2_message_recompute
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages, message_recompute, recorded_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
# Every looped layer reads messages in each pass after the first.
MESSAGE_CALLS = (END - START) * (PASSES - 1)
SEQ = 48


def _tiny():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _step(model):
    """The loss, every gradient, and how many of the forward's messages were alive when its backward began."""
    model.zero_grad(set_to_none=True)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    input_ids = torch.randint(3, vocab, (1, SEQ), generator=torch.Generator().manual_seed(1))
    with recorded_messages() as messages:
        loss = model(input_ids=input_ids, labels=input_ids).loss
        alive = sum(message() is not None for message in messages)
        assert len(messages) == MESSAGE_CALLS
        loss.backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return loss.detach(), grads, alive


def _assert_same_step(step, reference) -> None:
    (loss, grads, _), (reference_loss, reference_grads, _) = step, reference
    assert torch.equal(loss, reference_loss)
    assert grads.keys() == reference_grads.keys()
    differ = [name for name, grad in grads.items() if not torch.equal(grad, reference_grads[name])]
    assert not differ, f"gradients that changed: {differ}"


@pytest.mark.parametrize("unchecked", [(), (START,), tuple(range(START, END))], ids=["none", "one_looped", "looped"])
def test_checkpointed_looped_layers_free_their_messages_and_keep_the_step(unchecked):
    model = _tiny()
    apply_checkpointing_policy(model, unchecked)
    held = _step(model)
    assert held[2] == MESSAGE_CALLS
    with message_recompute():
        recomputed = _step(model)
    # An unchecked looped layer's gate saves its messages for its own backward.
    assert recomputed[2] == len(unchecked) * (PASSES - 1)
    _assert_same_step(recomputed, held)


def test_the_patches_apply_once():
    residual = loop_modeling.Inkling2LoopMessageAttentionResidual
    layer = loop_modeling.Inkling2LoopSlidingLoopDecoderLayer
    read = residual.forward
    with message_recompute():
        wrapped, call = residual.forward, layer.__call__
        apply_inkling2_message_recompute()
        assert residual.forward is wrapped and wrapped.__wrapped__ is read and layer.__call__ is call


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
