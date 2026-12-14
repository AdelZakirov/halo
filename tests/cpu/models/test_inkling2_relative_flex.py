"""``inkling2_relative_flex`` off CUDA: its block mask and the relative-logit kernel's bounds against the dense mask
they stand for, its logits against the eager path on padded and packed rows on FlexAttention and on the kernel's route,
KV-cache decoding, the warm-up's coverage of the first training and scoring rows, the family's short convolutions on
packed rows, and the resolvers' choice of the attention, of the kernel and of its forward."""

from __future__ import annotations

import contextlib
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention

from halo.model_loading.parallel import whole_model
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.attention.selection import _TOOLKIT_ATTENTION_REGISTRARS, resolve_attn_implementation
from halo.models.families.inkling2 import UPSTREAM_GET_RELATIVE_DISTANCE, apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.loops import layer_passes
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, find_moe_family_spec
from tests.common.composite_rows import composite_model_and_rows
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


# Inkling 2, and Inkling-2-Mini, whose looped layers call the kernel once per pass.
FAMILIES = ("inkling2_text", "inkling2_loop_text")


def _model(dtype: torch.dtype = torch.float32, family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(dtype)


def _layer_calls(model) -> int:
    return sum(layer_passes(model.config))


def _ids(model, *shape, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, model.config.vocab_size, shape, generator=torch.Generator().manual_seed(seed))


def _packed_positions(documents=DOCUMENTS) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)


@contextlib.contextmanager
def kernel_on_cpu(calls: list | None = None):
    """The kernel on Dynamo's eager backend, which a CPU runs, with FlexAttention's refusal of a CPU backward lifted.
    ``calls`` receives the ``(queries, keys)`` of each compiled call."""
    compiled = torch.compile(flex_attention, dynamic=True, backend="aot_eager")

    def traced(query, key, value, **kwargs):
        if calls is not None:
            calls.append((query.shape[2], key.shape[2]))
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _logits(model, attn_implementation: str, input_ids, **kwargs) -> torch.Tensor:
    model.config._attn_implementation = attn_implementation
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False, **kwargs).logits


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def _dense_reference(position_ids, padding_mask, window, batch, length) -> torch.Tensor:
    """``[batch, q_len, kv_len]``, written over the document index of each token as the eager mask reads it."""
    documents = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
    index = torch.arange(length)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding_mask is not None:
        keep = keep & padding_mask.bool()[:, None, :]
    return keep


def _left_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[-1, :37] = 0
    return mask


def _right_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[0, -150:] = 0
    return mask


# Past FlexAttention's 128-token tile, so the block layout has full, partial and empty blocks.
_MASK_LENGTH = 520
_MASK_CASES = {
    "one document": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, None, 1),
    "window": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, 300, 1),
    "packed row": (_packed_positions((260, 219, 41)), None, None, 1),
    "packed row, window": (_packed_positions((260, 219, 41)), None, 300, 1),
    "left padding": (torch.arange(_MASK_LENGTH).unsqueeze(0), _left_padded(2, _MASK_LENGTH), None, 2),
    "right padding, window": (torch.arange(_MASK_LENGTH).unsqueeze(0), _right_padded(2, _MASK_LENGTH), 300, 2),
}


@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_block_mask_is_the_dense_mask_of_the_documents_window_and_padding(case):
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)

    def reference_mod(b, h, q_idx, kv_idx):
        return reference[b, q_idx, kv_idx]

    expected = create_block_mask(reference_mod, B=batch, H=None, Q_LEN=_MASK_LENGTH, KV_LEN=_MASK_LENGTH, device="cpu")
    block_mask = kernel._batch_block_mask(position_ids, padding_mask, window, batch, _MASK_LENGTH)
    per_score = create_mask(block_mask.mask_mod, batch, 1, _MASK_LENGTH, _MASK_LENGTH, device="cpu")
    assert torch.equal(per_score[:, 0], reference)
    assert torch.equal(block_mask.to_dense(), expected.to_dense())
    assert torch.equal(block_mask.kv_num_blocks, expected.kv_num_blocks)
    assert torch.equal(block_mask.full_kv_num_blocks, expected.full_kv_num_blocks)
    assert expected.full_kv_num_blocks.sum() > 0, "premise: the case has full blocks"


@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_kernel_bounds_are_the_dense_mask_of_the_documents_window_and_padding(case):
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)
    first, last, valid = kernel._batch_reach(position_ids, padding_mask, window, batch, _MASK_LENGTH)
    assert all(bound.dtype == torch.int32 and bound.shape == (batch, _MASK_LENGTH) for bound in (first, last))
    assert (valid is None) == (padding_mask is None)
    index = torch.arange(_MASK_LENGTH)
    reach = (index[None, None, :] <= index[None, :, None]) & (index[None, None, :] >= first[:, :, None])
    keep = reach if valid is None else reach & valid.bool()[:, None, :]
    assert torch.equal(keep, reference)
    readers = torch.where(reach, index[None, :, None], -1).amax(dim=1)
    assert torch.equal(last, readers.to(torch.int32)), "last[b, k] is the last query whose reach holds key k"


def test_a_row_shorter_than_two_tiles_pads_with_tokens_that_reach_themselves_alone():
    length, padded = 40, kernel._MIN_ROW_LENGTH
    block_mask = kernel._batch_block_mask(_packed_positions((25, 15)), None, 10, 1, length)
    per_score = create_mask(block_mask.mask_mod, 1, 1, padded, padded, device="cpu")[0, 0]
    reference = _dense_reference(_packed_positions((25, 15)), None, 10, 1, length)[0]
    assert torch.equal(per_score[:length, :length], reference)
    assert not per_score[:length, length:].any() and not per_score[length:, :length].any()
    assert torch.equal(per_score[length:, length:], torch.eye(padded - length, dtype=torch.bool))


def test_one_forward_builds_each_block_mask_once():
    position_ids = _packed_positions()
    first = kernel._batch_block_mask(position_ids, None, 16, 1, sum(DOCUMENTS))
    assert kernel._batch_block_mask(position_ids, None, 16, 1, sum(DOCUMENTS)) is first
    assert kernel._batch_block_mask(position_ids, None, None, 1, sum(DOCUMENTS)) is not first


def test_one_forward_builds_the_kernel_bounds_once_beside_the_block_mask():
    position_ids, length = _packed_positions(), sum(DOCUMENTS)
    reach = kernel._batch_reach(position_ids, None, 16, 1, length)
    block_mask = kernel._batch_block_mask(position_ids, None, 16, 1, length)
    assert kernel._batch_reach(position_ids, None, 16, 1, length) is reach
    assert kernel._batch_block_mask(position_ids, None, 16, 1, length) is block_mask
    assert kernel._batch_reach(position_ids, None, None, 1, length) is not reach
    assert kernel._batch_reach(position_ids, torch.ones(1, length, dtype=torch.long), 16, 1, length) is not reach


def test_a_padded_batch_matches_eager():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    eager = _logits(model, "eager", input_ids, attention_mask=attention_mask)
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, attention_mask=attention_mask)
    assert len(calls) == model.config.num_hidden_layers, "one call per layer for the whole batch"
    real = attention_mask.bool()
    assert _gap(flex[real], eager[real]) < TOLERANCE


def test_an_uncached_forward_builds_no_dense_relative_distance():
    """transformers 5.24 builds two int64 ``[q_len, kv_len]`` distance matrices per forward, of which the kernel reads
    the shape alone: every layer gets a zero-stride view."""
    bias_cls = inkling2_modeling.Inkling2RelativePositionBias
    patched, seen = bias_cls.forward, []

    def recording(self, hidden_states, relative_distance, position_ids):
        seen.append(relative_distance)
        return patched(self, hidden_states, relative_distance, position_ids)

    model = _model()
    with mock.patch.object(bias_cls, "forward", recording), kernel_on_cpu():
        _logits(model, INKLING2_RELATIVE_FLEX, _ids(model, 1, LENGTH))
    assert len(seen) == model.config.num_hidden_layers
    assert all(d.shape == (LENGTH, LENGTH) and d.untyped_storage().nbytes() == d.element_size() for d in seen)


def test_the_eager_bias_rebuilds_the_distances_upstream_builds():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    patched = _logits(model, "eager", input_ids)
    with mock.patch.object(inkling2_modeling, "get_relative_distance", UPSTREAM_GET_RELATIVE_DISTANCE):
        upstream = _logits(model, "eager", input_ids)
    torch.testing.assert_close(patched, upstream, rtol=0, atol=0)


def test_an_image_row_runs_its_vision_tower_on_the_eager_attention():
    """The composite's vision config takes the kernel's name with the text config, and its attention passes no
    relative bias or sinks."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("inkling2")
    model.eval()
    row = {key: value for key, value in image_row.items() if key != "labels"}
    input_ids = row.pop("input_ids")
    eager = _logits(model, "eager", input_ids, **row)
    assert model.config.vision_config._attn_implementation == "eager"
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, **row)
    assert model.config.vision_config._attn_implementation == INKLING2_RELATIVE_FLEX
    assert len(calls) == model.config.text_config.num_hidden_layers, "the text layers alone reach the kernel"
    assert _gap(flex, eager) < TOLERANCE


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_packed_row_scores_each_document_as_that_document_alone(attn_implementation, family):
    """On eager the attention reads the documents off its own mask, so the row isolates through the convolution
    patches alone."""
    model = _model(family=family)
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    with kernel_on_cpu():
        packed = _logits(model, attn_implementation, input_ids, position_ids=_packed_positions())
        alone = torch.cat(
            [_logits(model, attn_implementation, document) for document in input_ids.split(DOCUMENTS, dim=1)], dim=1
        )
        crossed = _logits(model, attn_implementation, input_ids)
    assert _gap(packed, alone) < TOLERANCE
    assert _gap(crossed, alone) > 100 * TOLERANCE, "premise: the row read as one document differs"


@pytest.mark.parametrize("family", FAMILIES)
def test_packed_gradients_are_the_documents_alone_on_eager(family):
    """The convolution patches carry the gradient of each document to its own tokens only."""
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)

    def gradients(ids, **kwargs) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, use_cache=False, **kwargs).logits.float().square().mean(-1).sum().backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    packed = gradients(input_ids, position_ids=_packed_positions())
    alone: dict[str, torch.Tensor] = {}
    for document in input_ids.split(DOCUMENTS, dim=1):
        for name, grad in gradients(document).items():
            alone[name] = alone.get(name, 0) + grad
    assert packed.keys() == alone.keys()
    for name, grad in alone.items():
        gap = ((packed[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-6)).item()
        assert gap < TOLERANCE, f"{name}: {gap:.2e}"


@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_batch_whose_rows_restart_is_refused(attn_implementation):
    """The kernel isolates each row's documents, the short convolutions those of one ``[1, N]`` row only."""
    model = _model()
    input_ids = _ids(model, 2, sum(DOCUMENTS))
    with kernel_on_cpu(), pytest.raises(ValueError, match=r"position_ids of shape \(2, 64\) restart inside a row"):
        _logits(model, attn_implementation, input_ids, position_ids=_packed_positions().expand(2, -1).contiguous())


def test_a_batch_with_one_document_per_row_runs_with_per_row_positions():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    position_ids = torch.arange(LENGTH).unsqueeze(0).expand(2, -1).contiguous()
    with kernel_on_cpu():
        with_positions = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, position_ids=position_ids)
        without = _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    assert torch.equal(with_positions, without)


def _dense_relative_logit_attention(
    query,
    key,
    value,
    relative,
    sinks,
    first,
    last,
    valid,
    scale,
    *,
    peers_wait=True,
    replay=None,
    far_keys=False,
    flash_forward=False,
    flash_backward=False,
    window=None,
    relative_recompute=None,
) -> torch.Tensor:
    """The relative-logit kernel's contract in dense torch, so a CPU runs the route a CUDA device takes; its
    FlashAttention 4 forward and backward and the logits' recompute keep the contract."""
    batch, heads, length, _ = query.shape
    key, value = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (key, value))
    index = torch.arange(length, device=query.device)
    distance = index[:, None] - index[None, :]
    extent = relative.shape[-1]
    bias = relative.gather(-1, distance.clamp(0, extent - 1).expand(batch, heads, -1, -1))
    bias = bias.masked_fill((distance < 0) | (distance >= extent), 0.0)
    reached = index >= first[:, :, None]
    if far_keys:
        reached = reached | (distance >= extent)
    keep = (distance >= 0) & reached
    if valid is not None:
        keep = keep & valid.bool()[:, None, :]
    scores = (query @ key.transpose(-1, -2) * scale + bias).masked_fill(~keep[:, None], float("-inf"))
    out = torch.cat([scores, sinks], dim=-1).softmax(-1)[..., :-1] @ value
    # The kernel's [batch, tokens, heads, dim] storage.
    return out.transpose(1, 2).contiguous().transpose(1, 2)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_kernel_route_matches_eager_on_packed_and_padded_rows(monkeypatch, family):
    """With the kernel standing in as its dense contract, the bounds, logits and sinks the adapter hands it give eager's
    logits on a packed row past the window and on a left-padded batch; the same contract fed bounds that ignore the
    documents does not."""
    monkeypatch.setattr(kernel, "resolve_relative_logit_kernel", lambda *arguments: True)
    model = _model(family=family)
    packed_ids, position_ids = _ids(model, 1, sum(DOCUMENTS), seed=2), _packed_positions()
    padded_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(padded_ids)
    attention_mask[1, :7] = 0
    real = attention_mask.bool()
    eager_packed = _logits(model, "eager", packed_ids, position_ids=position_ids)
    eager_padded = _logits(model, "eager", padded_ids, attention_mask=attention_mask)

    monkeypatch.setattr(kernel, "relative_logit_attention", _dense_relative_logit_attention)
    packed = _logits(model, INKLING2_RELATIVE_FLEX, packed_ids, position_ids=position_ids)
    assert _gap(packed, eager_packed) < TOLERANCE
    padded = _logits(model, INKLING2_RELATIVE_FLEX, padded_ids, attention_mask=attention_mask)
    assert _gap(padded[real], eager_padded[real]) < TOLERANCE

    def one_document(query, key, value, relative, sinks, first, last, valid, scale, *, far_keys=False, **_):
        return _dense_relative_logit_attention(
            query, key, value, relative, sinks, first * 0, last, valid, scale, far_keys=far_keys
        )

    monkeypatch.setattr(kernel, "relative_logit_attention", one_document)
    crossed = _logits(model, INKLING2_RELATIVE_FLEX, packed_ids, position_ids=position_ids)
    assert _gap(crossed, eager_packed) > 100 * TOLERANCE, "premise: bounds that ignore the documents differ"


def _slots_handed_over(model, monkeypatch, train: bool) -> list[tuple[int, bool] | None]:
    """Per kernel call of one forward (and its backward when ``train``), the replay slot's identity and whether it held
    an entry; the stand-in takes an entry back and leaves one in an empty slot, as the kernel does."""
    handed: list[tuple[int, bool] | None] = []

    def recording(query, key, value, relative, sinks, first, last, valid, scale, *, replay=None, **_):
        handed.append(None if replay is None else (id(replay), bool(replay)))
        if replay is not None:
            if replay:
                replay.clear()
            else:
                replay["kept"] = True
        return _dense_relative_logit_attention(query, key, value, relative, sinks, first, last, valid, scale)

    monkeypatch.setattr(kernel, "relative_logit_attention", recording)
    input_ids = _ids(model, 1, LENGTH)
    with torch.set_grad_enabled(train):
        logits = model(input_ids=input_ids, use_cache=False).logits
    if train:
        logits.float().square().mean().backward()
    return handed


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("reentrant", [True, False], ids=["reentrant", "non-reentrant"])
def test_a_checkpoint_recompute_takes_back_its_first_pass_attention(monkeypatch, family, reentrant):
    """Each checkpointed layer call hands the kernel an empty slot on its first pass and that slot, holding what the
    kernel left, on its recompute; a forward under no_grad, and every call under HALO_RELATIVE_LOGIT_REPLAY=0, hand it
    none, so the recompute runs the kernel again."""
    monkeypatch.setattr(kernel, "resolve_relative_logit_kernel", lambda *arguments: True)
    model = _model(family=family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    calls = _layer_calls(model)

    handed = _slots_handed_over(model, monkeypatch, train=True)
    first, recompute = handed[:calls], handed[calls:]
    assert len(recompute) == calls, f"{len(handed)} kernel calls for {calls} layer calls"
    assert all(slot is not None and not slot[1] for slot in first), first
    assert all(slot is not None and slot[1] for slot in recompute), recompute
    assert sorted(slot[0] for slot in recompute) == sorted(slot[0] for slot in first)

    assert _slots_handed_over(model, monkeypatch, train=False) == [None] * calls
    monkeypatch.setenv("HALO_RELATIVE_LOGIT_REPLAY", "0")
    assert _slots_handed_over(model, monkeypatch, train=True) == [None] * (2 * calls)


def _far_key_calls(model, monkeypatch, input_ids, **kwargs) -> tuple[torch.Tensor, list[tuple[bool, bool]]]:
    """The logits, and per kernel call whether it took far keys and whether its ``first`` stops at the extent, with far
    keys able to run off CUDA and the kernel standing in as its dense contract."""
    monkeypatch.setattr(kernel, "far_keys_unsupported", lambda *arguments: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    calls: list[tuple[bool, bool]] = []

    def recording(query, key, value, relative, sinks, first, last, valid, scale, *, far_keys=False, **_):
        index = torch.arange(query.shape[2], dtype=first.dtype)
        calls.append((far_keys, torch.equal(first, (index - (relative.shape[-1] - 1)).clamp(min=0).expand_as(first))))
        return _dense_relative_logit_attention(
            query, key, value, relative, sinks, first, last, valid, scale, far_keys=far_keys
        )

    monkeypatch.setattr(kernel, "relative_logit_attention", recording)
    return _logits(model, INKLING2_RELATIVE_FLEX, input_ids, **kwargs), calls


@pytest.mark.parametrize("family", FAMILIES)
def test_full_attention_on_one_document_rows_takes_the_far_keys_apart(monkeypatch, family):
    """On rows of one document past two extents, each full-attention call hands the kernel far keys and bounds that
    stop at the extent, each sliding call neither, and the logits stay eager's."""
    monkeypatch.setattr(kernel, "resolve_relative_logit_kernel", lambda *arguments: True)
    model = _model(family=family)
    input_ids = _ids(model, 2, LENGTH)
    eager = _logits(model, "eager", input_ids)
    logits, calls = _far_key_calls(model, monkeypatch, input_ids)
    assert {far for far, _ in calls} == {True, False}, f"premise: full and sliding calls, got {calls}"
    assert all(stops_at_extent for far, stops_at_extent in calls if far), calls
    assert _gap(logits, eager) < TOLERANCE


@pytest.mark.parametrize("row", ["packed", "padded", "two extents", "knob off"], ids=lambda row: row.replace(" ", "-"))
def test_far_keys_stay_off_where_a_row_is_not_one_long_document(monkeypatch, row):
    """A packed row, a padded batch, a row of two extents and HALO_RELATIVE_LOGIT_FAR_KEYS=0 hand the kernel no far
    keys."""
    monkeypatch.setattr(kernel, "resolve_relative_logit_kernel", lambda *arguments: True)
    model = _model()
    kwargs, input_ids = {}, _ids(model, 1, LENGTH)
    if row == "packed":
        input_ids, kwargs = _ids(model, 1, sum(DOCUMENTS), seed=2), {"position_ids": _packed_positions()}
    elif row == "padded":
        kwargs = {"attention_mask": torch.ones_like(input_ids)}
        kwargs["attention_mask"][0, :5] = 0
    elif row == "two extents":
        input_ids = _ids(model, 1, 2 * model.config.rel_extent)
    else:
        monkeypatch.setenv("HALO_RELATIVE_LOGIT_FAR_KEYS", "0")
    _, calls = _far_key_calls(model, monkeypatch, input_ids, **kwargs)
    assert calls and not any(far for far, _ in calls), calls


def test_generation_decodes_on_the_eager_attention():
    """The prefill is a full-sequence forward on the kernel; each decode step has one query over the cached keys."""
    model = _model().eval()
    input_ids = _ids(model, 2, 30)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :5] = 0
    new_tokens = 8

    def generate(attn_implementation: str) -> torch.Tensor:
        model.config._attn_implementation = attn_implementation
        return model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=0,
        )

    eager = generate("eager")
    calls: list = []
    with kernel_on_cpu(calls):
        flex = generate(INKLING2_RELATIVE_FLEX)
    assert flex.shape == (2, 30 + new_tokens)
    assert torch.equal(flex, eager)
    prefill = [(kernel._MIN_ROW_LENGTH,) * 2] * model.config.num_hidden_layers
    assert calls == prefill, "the prefill alone runs the compiled kernel, its rows padded past one tile"


def _train_only_output_projections(model) -> None:
    """The first layer's attention inputs then require no gradient while grad mode is on."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith("o_proj.linear.weight"))


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("frozen", [False, True], ids=["full", "output projections only"])
def test_a_warmed_model_compiles_nothing_on_its_first_rows(frozen, family):
    """Training and scoring, on a packed ``[1, N]`` row and on a padded ``[B, L]`` batch."""
    model = _model(torch.bfloat16, family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    if frozen:
        _train_only_output_projections(model)
    padded_ids = _ids(model, 3, 200)
    attention_mask = torch.ones_like(padded_ids)
    attention_mask[1, :9] = 0
    rows = (
        {"input_ids": _ids(model, 1, 301, seed=2), "position_ids": _packed_positions((150, 111, 40))},
        {"input_ids": padded_ids, "attention_mask": attention_mask},
        {"input_ids": _ids(model, 1, 77, seed=3)},
    )
    calls: list = []
    with kernel_on_cpu(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        # Sliding and full layers share the tiny config's heads and relative extent: one signature, training and
        # forward-only, of one row and of several.
        assert len(calls) == 4
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for row in rows:
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**row, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    assert len(calls) == _layer_calls(model)


@pytest.mark.usefixtures("fresh_dynamo")
def test_a_warmed_call_compiles_nothing_whichever_of_its_inputs_train():
    """bf16, 300 tokens, after the warm-up: no call compiles a graph whether the queries, keys and values train beside
    frozen relative logits and sinks, or beside trained relative logits and frozen sinks (a first layer under LoRA), or
    the sinks train alone. Frozen sinks take no gradient; sinks trained alone take the one a call training every input
    gives them."""
    model = _model(torch.bfloat16)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    layer = next(module for module in model.modules() if isinstance(module, kernel._ATTENTION_CLASSES))
    length, heads, kv_heads = 300, layer.num_heads, layer.num_key_value_heads
    shapes = {
        "query": (1, heads, length, layer.head_dim),
        "key": (1, kv_heads, length, layer.head_dim),
        "value": (1, kv_heads, length, layer.head_dim),
        # Laid out as the relative-logits patch emits it, [batch, q_len, heads, rel_extent] transposed.
        "relative": (1, length, heads, layer.rel_extent),
        "sinks": (1, heads, length, 1),
    }
    generator = torch.Generator().manual_seed(6)
    base = {name: torch.randn(*shape, generator=generator).to(torch.bfloat16) for name, shape in shapes.items()}

    def sinks_gradient(trained: set[str]) -> torch.Tensor | None:
        inputs = {name: tensor.clone().requires_grad_(name in trained) for name, tensor in base.items()}
        out, _ = kernel.inkling2_relative_flex_attention(
            layer,
            inputs["query"],
            inputs["key"],
            inputs["value"],
            None,
            layer.scaling,
            position_bias=inputs["relative"].transpose(1, 2),
            sinks=inputs["sinks"],
        )
        out.float().square().mean().backward()
        return inputs["sinks"].grad

    with kernel_on_cpu():
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            every = sinks_gradient(set(shapes))
            projections = sinks_gradient({"query", "key", "value"})
            first_layer = sinks_gradient({"query", "key", "value", "relative"})
            alone = sinks_gradient({"sinks"})
    assert every is not None and every.abs().sum() > 0, "premise: the sinks take a gradient"
    assert projections is None and first_layer is None
    assert alone is not None and torch.equal(alone, every)


def test_the_warmup_compiles_the_relative_logit_kernel_where_it_serves_the_calls(monkeypatch):
    """In the layout the relative-logits patch emits, ``[batch, q_len, heads, rel_extent]``; FlexAttention compiles
    nothing."""
    model = _model(torch.bfloat16)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    warmed, calls = [], []
    monkeypatch.setattr(kernel, "resolve_relative_logit_kernel", lambda *arguments: True)
    monkeypatch.setattr(
        kernel,
        "warm_relative_logit_kernels",
        lambda *arguments, flash_forward, flash_backward: warmed.append((arguments, flash_forward, flash_backward)),
    )
    with kernel_on_cpu(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    layer = next(module for module in model.modules() if isinstance(module, kernel._ATTENTION_CLASSES))
    heads, extent = layer.num_heads, layer.rel_extent
    signature = (layer.num_key_value_heads, layer.head_dim, extent, heads * extent)
    assert warmed == [((torch.device("cpu"), torch.bfloat16, heads, *signature), False, False)]
    assert not calls


def test_the_warmup_skips_a_model_on_another_attention():
    model = _model()
    model.config._attn_implementation = "eager"
    with mock.patch.object(kernel, "inkling2_relative_flex_attention", side_effect=AssertionError("warmed")):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with pytest.raises(AssertionError, match="warmed"):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))


def test_every_load_warms_the_kernel_behind_the_fence(monkeypatch):
    warmed = []
    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda _: contextlib.nullcontext())
    for other in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, other, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        whole_model, "warm_inkling2_relative_flex_kernels", lambda model, *, dtype: warmed.append((model, dtype))
    )
    whole_model.warm_attention_kernels("model", dtype=torch.bfloat16)
    assert warmed == [("model", torch.bfloat16)]


def test_every_spec_kernel_has_its_registrar():
    named = {spec.toolkit_attention for spec in MOE_FAMILY_SPECS if spec.toolkit_attention}
    assert named == set(_TOOLKIT_ATTENTION_REGISTRARS)
    assert find_moe_family_spec("inkling2_text").toolkit_attention == INKLING2_RELATIVE_FLEX
    for name, register in _TOOLKIT_ATTENTION_REGISTRARS.items():
        assert register() == name


def _resolve(monkeypatch, pinned: str | None, *, cuda: bool) -> str:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(selection, "_detect_attention_impl", lambda: "flash_attention_2")
    config = _model().config
    return resolve_attn_implementation(config, pinned, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)


@pytest.mark.parametrize(
    ("pinned", "cuda", "expected"),
    [
        (None, True, INKLING2_RELATIVE_FLEX),
        (INKLING2_RELATIVE_FLEX, True, INKLING2_RELATIVE_FLEX),
        ("sdpa", True, INKLING2_RELATIVE_FLEX),
        ("eager", True, "eager"),
        (None, False, "eager"),
        ("sdpa", False, "eager"),
        (INKLING2_RELATIVE_FLEX, False, "eager"),
    ],
)
def test_the_family_resolves_to_its_kernel_on_cuda_unless_eager_is_pinned(monkeypatch, pinned, cuda, expected):
    assert _resolve(monkeypatch, pinned, cuda=cuda) == expected


def test_a_pin_the_kernel_replaces_is_named_in_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger=selection.logger.name):
        _resolve(monkeypatch, "sdpa", cuda=True)
        assert "ignoring attn_implementation='sdpa'" in caplog.text
        caplog.clear()
        _resolve(monkeypatch, None, cuda=True)
        _resolve(monkeypatch, "eager", cuda=True)
        assert "ignoring attn_implementation" not in caplog.text


KNOB = "HALO_RELATIVE_LOGIT_KERNEL"


def _resolve_kernel() -> bool:
    return kernel.resolve_relative_logit_kernel(torch.bfloat16, torch.device("cpu"), 128, 24, 8)


def test_an_unknown_kernel_mode_raises(monkeypatch):
    monkeypatch.setenv(KNOB, "fast")
    with pytest.raises(ValueError, match="HALO_RELATIVE_LOGIT_KERNEL='fast' is not one of .*auto"):
        kernel.relative_logit_kernel_mode()


def test_the_kernel_mode_defaults_to_auto(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert kernel.relative_logit_kernel_mode() == "auto"


def test_off_takes_flex_attention_where_the_kernel_can_run(monkeypatch):
    monkeypatch.setattr(kernel, "relative_logit_attention_unsupported", lambda *arguments: None)
    for mode, expected in (("auto", True), ("on", True), ("off", False)):
        monkeypatch.setenv(KNOB, mode)
        assert _resolve_kernel() is expected, mode


def test_auto_takes_flex_attention_where_the_kernel_cannot_run_and_says_why_once(monkeypatch, caplog):
    monkeypatch.setenv(KNOB, "auto")
    monkeypatch.setattr(kernel, "_logged_flex_reasons", set())
    with caplog.at_level("WARNING", logger=kernel.logger.name):
        assert _resolve_kernel() is False
        assert _resolve_kernel() is False
    assert caplog.text.count("runs on FlexAttention: the relative-logit kernel runs on CUDA, got cpu") == 1


def test_on_names_the_remedy_where_the_kernel_cannot_run(monkeypatch):
    monkeypatch.setenv(KNOB, "on")
    with pytest.raises(ValueError, match=r"=on cannot run: .*runs on CUDA, got cpu.*HALO_RELATIVE_LOGIT_KERNEL=auto"):
        _resolve_kernel()


FLASH_KNOB = "HALO_RELATIVE_LOGIT_FLASH_FORWARD"


def _resolve_flash(padded: bool = False) -> bool:
    return kernel.resolve_flash_forward(torch.bfloat16, torch.device("cpu"), 128, 1024, padded=padded)


def test_the_band_forward_is_off_by_default(monkeypatch):
    monkeypatch.delenv(FLASH_KNOB, raising=False)
    monkeypatch.setattr(kernel, "flash_forward_unsupported", lambda *arguments, **options: None)
    assert _resolve_flash() is False


def test_the_band_forward_names_the_remedy_where_it_cannot_run(monkeypatch):
    monkeypatch.setenv(FLASH_KNOB, "1")
    with pytest.raises(ValueError, match=r"=1 cannot run: .*runs on SM90\. Unset it"):
        _resolve_flash()


def test_the_band_forward_leaves_a_padded_batch_to_the_triton_forward(monkeypatch):
    monkeypatch.setenv(FLASH_KNOB, "1")
    monkeypatch.setattr(kernel, "flash_forward_unsupported", lambda *arguments, **options: None)
    assert _resolve_flash() is True
    assert _resolve_flash(padded=True) is False


FLASH_BACKWARD_KNOB = "HALO_RELATIVE_LOGIT_FLASH_BACKWARD"


def _runs_flash_backward(documents=(8,), padding_mask=None) -> bool:
    position_ids = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    query = torch.zeros(1, 4, position_ids.shape[1], 128, dtype=torch.bfloat16)
    return kernel._runs_flash_backward(position_ids, padding_mask, query, 1, position_ids.shape[1])


def test_the_flash_backward_is_off_by_default(monkeypatch):
    monkeypatch.delenv(FLASH_BACKWARD_KNOB, raising=False)
    monkeypatch.setattr(kernel, "flash_backward_unsupported", lambda *arguments, **options: None)
    assert _runs_flash_backward() is False


def test_the_flash_backward_names_the_remedy_where_it_cannot_run(monkeypatch):
    monkeypatch.setenv(FLASH_BACKWARD_KNOB, "1")
    with pytest.raises(ValueError, match=r"=1 cannot run: .*runs on SM100\. Unset it"):
        _runs_flash_backward()


def test_the_flash_backward_leaves_padding_and_second_documents_to_the_triton_backward(monkeypatch):
    monkeypatch.setenv(FLASH_BACKWARD_KNOB, "1")
    monkeypatch.setattr(kernel, "flash_backward_unsupported", lambda *arguments, **options: None)
    assert _runs_flash_backward() is True
    assert _runs_flash_backward(documents=(5, 3)) is False
    assert _runs_flash_backward(padding_mask=torch.ones(1, 8, dtype=torch.long)) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
