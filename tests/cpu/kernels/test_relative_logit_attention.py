"""The relative-logit kernel's host side: what it and FlashAttention 4's band forward refuse and why, the last query
reaching each key, the input checks that raise before any launch, the replay slot that carries one call's output
to the next, and the relative logits' recompute held in their place until the backward."""

import gc
import weakref

import pytest
import torch

from halo.kernels import relative_logit_attention as kernel
from halo.kernels.relative_logit_attention import (
    LAUNCH_CONFIGS,
    MAX_HEAD_DIM,
    last_reaching_queries,
    relative_logit_attention,
    relative_logit_attention_unsupported,
)
from halo.kernels.relative_logit_flash import flash_forward_unsupported

# Inkling-2-Mini's attention: 24 query heads over 8 K/V heads of 128.
MINI = {"dtype": torch.bfloat16, "device": torch.device("cuda", 0), "head_dim": 128, "heads": 24, "kv_heads": 8}
# The band forward's call at Inkling-2-Mini's attention: a head of 128 and a relative extent of 1,024.
FLASH_MINI = {
    "dtype": torch.bfloat16,
    "device": torch.device("cuda", 0),
    "head_dim": 128,
    "extent": 1024,
    "padded": False,
}


@pytest.fixture
def sm90(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))


@pytest.mark.usefixtures("sm90")
def test_the_kernel_runs_every_supported_dtype_and_head_width():
    for dtype in kernel.SUPPORTED_DTYPES:
        for head_dim in (kernel.MIN_DOT_EXTENT, 64, MAX_HEAD_DIM):
            assert relative_logit_attention_unsupported(**{**MINI, "dtype": dtype, "head_dim": head_dim}) is None


@pytest.mark.usefixtures("sm90")
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"device": torch.device("cpu")}, "runs on CUDA, got cpu"),
        ({"dtype": torch.float64}, "takes bf16, fp16 or fp32, got torch.float64"),
        ({"head_dim": 96}, "power-of-two head_dim from 16 to 128, got 96"),
        ({"head_dim": 256}, "power-of-two head_dim from 16 to 128, got 256"),
        ({"head_dim": 8}, "power-of-two head_dim from 16 to 128, got 8"),
        ({"kv_heads": 7}, "24 query heads do not group over 7 K/V heads"),
    ],
)
def test_the_kernel_names_what_it_cannot_run(overrides, reason):
    assert reason in relative_logit_attention_unsupported(**{**MINI, **overrides})


def test_the_kernel_refuses_an_architecture_it_was_not_tuned_on(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    assert 12 not in LAUNCH_CONFIGS, "premise: SM120 has no tuned launch configs"
    assert "tuned for SM [9, 10], got SM12x" in relative_logit_attention_unsupported(**MINI)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"dtype": torch.float32}, "takes bf16 or fp16, got torch.float32"),
        ({"head_dim": 64}, "takes a head of 128, got 64"),
        ({"extent": 1020}, "takes a relative extent divisible by 8, got 1020"),
        ({"padded": True}, "reads no padding mask"),
        ({"device": torch.device("cpu")}, "runs on SM90"),
    ],
)
def test_the_band_forward_names_what_it_cannot_run(overrides, reason):
    assert reason in flash_forward_unsupported(**{**FLASH_MINI, **overrides})


def test_the_band_forward_refuses_blackwell(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    assert "runs on SM90" in flash_forward_unsupported(**FLASH_MINI)


@pytest.mark.parametrize(
    ("capability", "reason"),
    [((9, 0), "FlashAttention 3 does not import"), ((10, 3), "FlashAttention 4 does not import")],
)
def test_the_far_keys_name_the_flash_kernel_of_their_architecture(monkeypatch, capability, reason):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    missing = {major: entry._replace(interface=lambda: None) for major, entry in kernel._FAR_KEY_KERNELS.items()}
    monkeypatch.setattr(kernel, "_FAR_KEY_KERNELS", missing)
    assert reason in kernel.far_keys_unsupported(torch.bfloat16, MINI["device"], 4096, 1024)


def test_the_far_keys_refuse_an_architecture_with_no_flash_kernel(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    assert "the far keys run on SM [9, 10]" in kernel.far_keys_unsupported(torch.bfloat16, MINI["device"], 4096, 1024)


def _reach(first: torch.Tensor) -> torch.Tensor:
    """``[batch, q, k]``, whether query ``q`` reaches key ``k``."""
    index = torch.arange(first.shape[-1])
    return (index[None, None, :] <= index[None, :, None]) & (index[None, None, :] >= first[:, :, None])


@pytest.mark.parametrize(
    "first",
    [
        torch.zeros(1, 9, dtype=torch.int32),
        torch.tensor([[0, 0, 0, 3, 3, 3, 3, 7, 7]], dtype=torch.int32),
        torch.tensor([[0, 0, 0, 1, 2, 3, 3, 5, 6], [0, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int32),
    ],
    ids=["one document", "three documents", "a window past a document start, one token a document"],
)
def test_last_is_the_last_query_whose_reach_holds_each_key(first):
    index = torch.arange(first.shape[-1])
    expected = torch.where(_reach(first), index[None, :, None], -1).amax(dim=1)
    last = last_reaching_queries(first)
    assert last.dtype == torch.int32
    assert torch.equal(last, expected.to(torch.int32))


@pytest.mark.parametrize("peers_wait", [False, True])
def test_an_unwarmed_variant_warns_only_where_peers_wait_on_its_compile(monkeypatch, caplog, peers_wait):
    monkeypatch.setattr(kernel, "_compiled_variants", set())
    variant = kernel.variant_key(torch.bfloat16, torch.device("cuda", 0), 24, 8, 128, 24 * 1024, False)
    for _ in range(2):
        kernel._note_variant(variant, peers_wait)
    assert kernel.compiled_variants() == {variant}
    assert caplog.text.count("load-time warm-up did not cover") == int(peers_wait)


def _inputs(**overrides) -> dict[str, torch.Tensor | None]:
    batch, heads, kv_heads, tokens, dim, extent = 2, 4, 2, 10, 16, 8
    first = torch.zeros(batch, tokens, dtype=torch.int32)
    inputs = {
        "query": torch.zeros(batch, heads, tokens, dim),
        "key": torch.zeros(batch, kv_heads, tokens, dim),
        "value": torch.zeros(batch, kv_heads, tokens, dim),
        "relative": torch.zeros(batch, heads, tokens, extent),
        "sinks": torch.zeros(batch, heads, tokens, 1),
        "first": first,
        "last": last_reaching_queries(first),
        "valid": None,
    }
    return {**inputs, **overrides}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"key": torch.zeros(2, 2, 9, 16)}, r"key/value \[batch, kv_heads, tokens, dim\]"),
        ({"relative": torch.zeros(2, 4, 9, 8)}, r"relative \[batch, heads, tokens, extent\]"),
        ({"sinks": torch.zeros(2, 4, 10)}, r"sinks \[batch, heads, tokens, 1\]"),
        ({"relative": torch.zeros(2, 4, 10, 8, dtype=torch.bfloat16)}, "one dtype for Q/K/V and the relative logits"),
        ({"first": torch.zeros(2, 10, dtype=torch.int64)}, r"first as int32 \[batch, tokens\]"),
        ({"valid": torch.ones(2, 9, dtype=torch.int32)}, r"valid as int32 \[batch, tokens\]"),
        ({}, "runs on CUDA, got cpu"),
    ],
)
def test_malformed_inputs_raise_before_any_launch(overrides, message):
    with pytest.raises(ValueError, match=message):
        relative_logit_attention(**_inputs(**overrides), scale=0.25)


def _forward_stand_in(calls: list):
    def run_forward(query, *arguments):
        calls.append(query.shape)
        batch, heads, tokens, dim = query.shape
        return torch.randn(batch, tokens, heads, dim), torch.randn(batch, heads, tokens)

    return run_forward


def test_a_replay_slot_carries_the_first_calls_output_to_the_next_without_a_launch(monkeypatch):
    monkeypatch.setattr(kernel, "relative_logit_attention_unsupported", lambda *arguments: None)
    calls: list = []
    monkeypatch.setattr(kernel, "_run_forward", _forward_stand_in(calls))
    slot: dict = {}
    first = relative_logit_attention(**_inputs(), scale=0.25, replay=slot)
    assert len(calls) == 1 and len(slot) == 1
    ((storage, lse),) = slot.values()
    assert first.data_ptr() == storage.data_ptr() and torch.equal(first, storage.transpose(1, 2))

    again = relative_logit_attention(**_inputs(), scale=0.25, replay=slot)
    assert len(calls) == 1, "the replayed call launched the forward"
    assert not slot, "the replayed call left its entry behind"
    assert again.data_ptr() == storage.data_ptr() and torch.equal(again, first)

    relative_logit_attention(**_inputs(), scale=0.25)
    assert len(calls) == 2, "a call without a slot runs the forward"


def test_a_replayed_output_that_does_not_fit_the_call_raises(monkeypatch):
    monkeypatch.setattr(kernel, "relative_logit_attention_unsupported", lambda *arguments: None)
    calls: list = []
    monkeypatch.setattr(kernel, "_run_forward", _forward_stand_in(calls))
    slot: dict = {}
    relative_logit_attention(**_inputs(), scale=0.25, replay=slot)
    first = torch.zeros(2, 9, dtype=torch.int32)
    shorter = _inputs(
        query=torch.zeros(2, 4, 9, 16),
        key=torch.zeros(2, 2, 9, 16),
        value=torch.zeros(2, 2, 9, 16),
        relative=torch.zeros(2, 4, 9, 8),
        sinks=torch.zeros(2, 4, 9, 1),
        first=first,
        last=last_reaching_queries(first),
    )
    with pytest.raises(RuntimeError, match="must repeat its first call's inputs"):
        relative_logit_attention(**shorter, scale=0.25, replay=slot)
    assert len(calls) == 1


def _backward_stand_in(relatives: list):
    def run_backward(query, key, value, relative, sinks, *arguments):
        relatives.append(relative)
        return (
            torch.zeros_like(query),
            torch.zeros_like(key),
            torch.zeros_like(value),
            torch.zeros_like(relative),
            torch.zeros_like(sinks.squeeze(-1)),
        )

    return run_backward


def _recompute_inputs(monkeypatch, extent: int):
    """Stand-in kernels, inputs that take gradients and a relative logits' product with its recompute and the count
    of its runs."""
    monkeypatch.setattr(kernel, "relative_logit_attention_unsupported", lambda *arguments: None)
    monkeypatch.setattr(kernel, "_run_forward", _forward_stand_in([]))
    relatives: list = []
    monkeypatch.setattr(kernel, "_run_backward", _backward_stand_in(relatives))
    inputs = _inputs()
    for name in ("query", "key", "value"):
        inputs[name] = inputs[name].requires_grad_()
    states = torch.randn(2, 4, 10, 1, requires_grad=True)
    scale = torch.arange(extent, dtype=torch.float32)
    runs: list = []

    def recompute():
        runs.append(1)
        return states * scale

    inputs["relative"] = recompute()
    runs.clear()
    return inputs, recompute, runs, relatives


def test_a_relative_recompute_is_held_in_the_logits_place_and_run_at_the_backward(monkeypatch):
    # An extent of 16 keeps the logits' strides on the 16-element alignment, so the kernel reads them in place.
    inputs, recompute, runs, relatives = _recompute_inputs(monkeypatch, 16)
    expected = inputs["relative"].detach().clone()
    logits = weakref.ref(inputs["relative"])
    output = relative_logit_attention(**inputs, scale=0.25, relative_recompute=recompute)
    del inputs["relative"]
    gc.collect()
    assert logits() is None, "the call held the relative logits past the forward"
    assert not runs, "the forward ran the recompute"
    output.sum().backward()
    assert len(runs) == 1 and len(relatives) == 1
    assert torch.equal(relatives[0], expected), "the backward read other logits than the recompute's"


def test_logits_copied_to_the_kernels_layout_are_held_and_the_recompute_never_runs(monkeypatch):
    # An extent of 8 puts the logits' strides off the alignment, so the kernel copies them.
    inputs, recompute, runs, relatives = _recompute_inputs(monkeypatch, 8)
    expected = inputs["relative"].detach().clone()
    relative_logit_attention(**inputs, scale=0.25, relative_recompute=recompute).sum().backward()
    assert not runs, "the recompute ran though the kernel read a copy"
    assert torch.equal(relatives[0], expected)


def test_a_recompute_that_returns_another_layout_raises_at_the_backward(monkeypatch):
    inputs, _, _, _ = _recompute_inputs(monkeypatch, 16)
    other = inputs["relative"].detach().transpose(1, 2).contiguous().transpose(1, 2)
    output = relative_logit_attention(**inputs, scale=0.25, relative_recompute=lambda: other)
    with pytest.raises(RuntimeError, match="the relative logits' recompute returned"):
        output.sum().backward()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
