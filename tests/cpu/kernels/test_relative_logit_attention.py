"""The relative-logit kernel's host side: what it refuses and why, the last query reaching each key, and the input
checks that raise before any launch."""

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

# Inkling-2-Mini's attention: 24 query heads over 8 K/V heads of 128.
MINI = {"dtype": torch.bfloat16, "device": torch.device("cuda", 0), "head_dim": 128, "heads": 24, "kv_heads": 8}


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
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    assert 10 not in LAUNCH_CONFIGS, "premise: Blackwell has no tuned launch configs"
    assert "tuned for SM [9], got SM10x" in relative_logit_attention_unsupported(**MINI)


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
