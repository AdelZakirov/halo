#!/usr/bin/env python
"""Inkling 2's attention on the relative-logit kernel, through ``inkling2_relative_flex``: the output and every gradient
against an fp64 dense reference on packed, sliding, padded and one-token rows at fp32, bf16 and fp16, and on one long
document whose far keys run on FlashAttention 3; at Inkling-2-Mini's heads, a bf16 error no larger than FlexAttention's
and a forward and backward faster than it; outputs and gradients repeated bit for bit under deterministic algorithms;
and no binary compiled after the warm-up, by the kernel over any length, batch, padding and far keys or by a warmed
model's first training and scoring steps. With the forward on FlashAttention 4's band kernel
(``HALO_RELATIVE_LOGIT_FLASH_FORWARD``): the same bounds against fp64, no further from it than the Triton forward, a
padded batch left to the Triton forward, a faster forward, a CUDA graph replay, and no compile after the warm-up."""

import contextlib
import os
import statistics
import sys
from unittest import mock

import torch

from halo.kernels import relative_logit_attention as kernel
from halo.kernels import relative_logit_flash
from halo.models.attention import inkling2_relative_flex as adapter
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_RELATIVE_LOGIT_KERNEL"
FLASH_KNOB = "HALO_RELATIVE_LOGIT_FLASH_FORWARD"
# Query heads, K/V heads, head width, relative extent.
SMALL = (6, 2, 32, 96)
MINI = (24, 8, 128, 1024)
# Batch, tokens, heads, sliding window, document lengths, padded tokens of the last row (negative: on the right).
CASES = {
    "documents, window": (1, 300, SMALL, 64, (100, 150, 50), 0),
    "one document, full": (1, 300, SMALL, None, None, 0),
    "window past the extent": (1, 300, SMALL, 200, (250, 50), 0),
    "left padding, window": (2, 300, SMALL, 64, None, 37),
    "right padding, full": (2, 300, SMALL, None, None, -50),
    "short row": (1, 77, SMALL, 64, None, 0),
    "one token": (1, 1, SMALL, 64, None, 0),
    "mini, documents, window": (1, 2048, MINI, 1024, (700, 1348), 0),
    "mini, documents, full": (1, 2600, MINI, None, (2100, 500), 0),
    "mini, one document, full": (1, 2600, MINI, None, None, 0),
    "mini, rows of documents, window": (3, 1024, MINI, 1024, (300, 724), 0),
    "mini, left padding, window": (2, 1100, MINI, 1024, None, 37),
    "mini, short row": (1, 77, MINI, 1024, None, 0),
    "mini, one token": (1, 1, MINI, 1024, None, 0),
}
# Where the adapter runs the far keys on FlashAttention 3 at 16 bits: one document past two extents, no padding.
FAR_KEY_CASES = ("one document, full", "mini, one document, full")
# Inkling-2-Mini's heads, which FlashAttention 4's band forward takes in bf16 and fp16; it leaves a padded batch to the
# Triton forward.
FLASH_CASES = tuple((name, torch.bfloat16) for name in CASES if name.startswith("mini")) + (
    ("mini, documents, window", torch.float16),
)
# The band forward's bf16 error over the Triton forward's, at most: on these cases it ran 0.95 to 1.00 on one H200.
FLASH_ERROR_BOUND = 1.1
# Relative error against fp64 of the output and of each gradient, as a share of the reference's norm.
TOLERANCE = {torch.float32: 5e-6, torch.bfloat16: 1e-2, torch.float16: 2e-3}
# The kernel's bf16 error over FlexAttention's, at most: over 16 input draws it ran 0.75 to 0.85 on the output and
# every gradient but the sinks', which ran 1.04 to 1.17, both near 2e-3.
FLEX_ERROR_BOUND = {"sinks": 1.25}
# Lengths a step may bring, past and on Triton's divisibility-by-16 classes.
STEP_LENGTHS = (1, 37, 512, 513, 2049, 4100)
_KERNELS = (
    kernel._forward_kernel,
    kernel._query_gradient_kernel,
    kernel._key_gradient_kernel,
    kernel._merge_far_keys_kernel,
)


@contextlib.contextmanager
def kernel_mode(mode: str, knob: str = KNOB):
    previous = os.environ.get(knob)
    os.environ[knob] = mode
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(knob)
        else:
            os.environ[knob] = previous


@contextlib.contextmanager
def deterministic_algorithms():
    """FlashAttention 3, which runs the far keys, reduces their gradients in a fixed order only under these."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


def _position_ids(length: int, documents) -> torch.Tensor:
    if documents is None:
        return torch.arange(length, device="cuda").unsqueeze(0)
    return torch.cat([torch.arange(n, device="cuda") for n in documents]).unsqueeze(0)


def _padding_mask(batch: int, length: int, padded: int) -> torch.Tensor | None:
    if not padded:
        return None
    mask = torch.ones(batch, length, dtype=torch.long, device="cuda")
    if padded > 0:
        mask[-1, :padded] = 0
    else:
        mask[-1, padded:] = 0
    return mask


def _storages(batch: int, length: int, heads, dtype: torch.dtype, seed: int) -> dict[str, torch.Tensor]:
    """Inputs in the ``[batch, tokens, heads, ...]`` storage the layers emit."""
    query_heads, kv_heads, dim, extent = heads
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(dtype)

    return {
        "query": draw(batch, length, query_heads, dim),
        "key": draw(batch, length, kv_heads, dim),
        "value": draw(batch, length, kv_heads, dim),
        "relative": draw(batch, length, query_heads, extent, scale=0.5),
        "sinks": draw(batch, length, query_heads),
    }


def _grad_output(batch: int, length: int, heads, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """The output's gradient in the layer's ``[batch, heads, tokens, dim]`` view."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(batch, length, heads[0], heads[2], device="cuda", generator=generator).to(dtype).transpose(1, 2)


def _layer_views(leaves: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """The layer's ``[batch, heads, tokens, ...]`` views; the sinks ``[batch, heads, tokens, 1]``."""
    query, key, value, relative, sinks = (leaves[name].transpose(1, 2) for name in leaves)
    return query, key, value, relative, sinks.unsqueeze(-1)


def _output_and_gradients(attention, storages, grad_output, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    leaves = {name: tensor.detach().to(dtype).requires_grad_() for name, tensor in storages.items()}
    out = attention(*_layer_views(leaves))
    out.backward(grad_output.to(dtype))
    return {"output": out.detach(), **{name: leaf.grad for name, leaf in leaves.items()}}


def _through_adapter(position_ids, padding_mask, window, scale):
    """The attention a layer calls, ``[batch, heads, tokens, dim]``, on whichever path ``HALO_RELATIVE_LOGIT_KERNEL``
    picks."""

    def attention(query, key, value, relative, sinks):
        out, _ = inkling2_relative_flex_attention(
            None,
            query,
            key,
            value,
            padding_mask,
            scale,
            sliding_window=window,
            position_bias=relative,
            sinks=sinks,
            position_ids=position_ids,
        )
        return out.transpose(1, 2)

    return attention


def _reference(position_ids, padding_mask, window, scale):
    """The eager attention's arithmetic on its own mask: causal, within a document, within the window, on a key that is
    not padding."""

    def attention(query, key, value, relative, sinks):
        batch, heads, length, _ = query.shape
        key, value = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (key, value))
        index = torch.arange(length, device=query.device)
        distance = index[:, None] - index[None, :]
        extent = relative.shape[-1]
        bias = relative.gather(-1, distance.clamp(0, extent - 1).expand(batch, heads, -1, -1))
        bias = bias.masked_fill((distance < 0) | (distance >= extent), 0.0)
        documents = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
        keep = (distance >= 0) & (documents[:, :, None] == documents[:, None, :])
        if window is not None:
            keep = keep & (distance < window)
        if padding_mask is not None:
            keep = keep & padding_mask.bool()[:, None, :]
        scores = (query @ key.transpose(-1, -2) * scale + bias).masked_fill(~keep[:, None], float("-inf"))
        return torch.cat([scores, sinks], dim=-1).softmax(-1)[..., :-1] @ value

    return attention


def _errors(got: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict[str, float]:
    return {
        name: ((got[name].double() - reference[name]).norm() / reference[name].norm()).item() for name in reference
    }


def _case(name: str, dtype: torch.dtype):
    batch, length, heads, window, documents, padded = CASES[name]
    position_ids, padding_mask = _position_ids(length, documents), _padding_mask(batch, length, padded)
    scale = heads[2] ** -0.5
    # Drawn in ``dtype``, so the reference reads the very values the kernel does.
    storages = _storages(batch, length, heads, dtype, seed=length)
    grad_output = _grad_output(batch, length, heads, dtype, seed=length + 1)
    reference = _output_and_gradients(
        _reference(position_ids, padding_mask, window, scale), storages, grad_output, torch.float64
    )
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    return _through_adapter(position_ids, padding_mask, window, scale), storages, grad_output, reference


def check_matches_fp64(name: str, dtype: torch.dtype) -> None:
    """Within the dtype's tolerance on the output and every gradient, and the same bits on a second call."""
    attention, storages, grad_output, reference = _case(name, dtype)
    with kernel_mode("on"), deterministic_algorithms():
        got = _output_and_gradients(attention, storages, grad_output, dtype)
        again = _output_and_gradients(attention, storages, grad_output, dtype)
    errors = _errors(got, reference)
    worst = max(errors, key=errors.get)
    log(f"  {name}, {dtype}: worst {worst} {errors[worst]:.2e}")
    assert errors[worst] < TOLERANCE[dtype], f"{worst} is {errors[worst]:.2e} from fp64"
    for tensor_name, tensor in got.items():
        assert torch.equal(tensor, again[tensor_name]), f"a second call's {tensor_name} differs"


def check_far_keys_run_where_one_document_outruns_two_extents(name: str) -> None:
    """The adapter merges FlashAttention 3's far keys into each 16-bit call of one long document, once forward and once
    backward, and into no call of two documents."""
    attention, storages, grad_output, _ = _case(name, torch.bfloat16)
    merges = mock.patch.object(kernel, "_merge_far_keys", wraps=kernel._merge_far_keys)
    gradients = mock.patch.object(kernel, "_add_far_key_gradients", wraps=kernel._add_far_key_gradients)
    with kernel_mode("on"), merges as merged, gradients as added:
        _output_and_gradients(attention, storages, grad_output, torch.bfloat16)
    expected = 1 if name in FAR_KEY_CASES else 0
    assert (merged.call_count, added.call_count) == (expected, expected), (merged.call_count, added.call_count)


def check_a_reference_that_crosses_documents_fails_the_comparison() -> None:
    """Negative control: the same comparison against a reference reading one document misses by far."""
    batch, length, heads, window, documents, _ = CASES["documents, window"]
    attention, storages, grad_output, _ = _case("documents, window", torch.float32)
    crossed = _output_and_gradients(
        _reference(_position_ids(length, None), None, window, heads[2] ** -0.5), storages, grad_output, torch.float64
    )
    with kernel_mode("on"):
        got = _output_and_gradients(attention, storages, grad_output, torch.float32)
    assert _errors(got, crossed)["output"] > 100 * TOLERANCE[torch.float32]


def check_bf16_no_further_from_fp64_than_flex() -> None:
    attention, storages, grad_output, reference = _case("mini, documents, window", torch.bfloat16)
    errors = {}
    for mode in ("on", "off"):
        with kernel_mode(mode):
            errors[mode] = _errors(_output_and_gradients(attention, storages, grad_output, torch.bfloat16), reference)
    for name in reference:
        log(f"  bf16 vs fp64, {name}: kernel {errors['on'][name]:.2e}, flex {errors['off'][name]:.2e}")
    for name in reference:
        bound = FLEX_ERROR_BOUND.get(name, 1.0)
        assert errors["on"][name] <= bound * errors["off"][name], f"the kernel's {name} is over {bound}x flex's error"
    gradients = [name for name in reference if name != "output"]
    kernel_error, flex_error = (sum(errors[mode][name] for name in gradients) for mode in ("on", "off"))
    assert kernel_error <= flex_error, f"summed gradient error {kernel_error:.2e} against flex's {flex_error:.2e}"


def _milliseconds(fn, repeats: int = 10) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def check_faster_than_flex() -> None:
    """bf16 at Inkling-2-Mini's heads over 8,192 tokens of four documents, on a sliding and a full layer: one call's
    forward and backward."""
    length, documents = 8192, (2048,) * 4
    storages = _storages(1, length, MINI, torch.bfloat16, seed=7)
    leaves = {name: tensor.requires_grad_() for name, tensor in storages.items()}
    views = _layer_views(leaves)
    grad_output = _grad_output(1, length, MINI, torch.bfloat16, seed=8)
    position_ids = _position_ids(length, documents)
    for window in (1024, None):
        attention = _through_adapter(position_ids, None, window, MINI[2] ** -0.5)
        times = {}
        for mode in ("on", "off"):
            with kernel_mode(mode):
                times[mode] = _milliseconds(lambda attention=attention: attention(*views).backward(grad_output))
        log(f"  window {window}: kernel {times['on']:.2f} ms, flex {times['off']:.2f} ms forward and backward")
        assert times["on"] < times["off"], f"window {window}: the kernel is no faster than flex"


def check_flash_forward_runs_here() -> None:
    reason = relative_logit_flash.flash_forward_unsupported(
        torch.bfloat16, torch.device("cuda"), MINI[2], MINI[3], padded=False
    )
    assert reason is None, reason


def check_flash_forward_matches_fp64(name: str, dtype: torch.dtype) -> None:
    """Within the dtype's tolerance of fp64 on the output and every gradient and no further from it than the Triton
    forward, the same bits on a second call, and the band forward run on each call of a batch without padding."""
    attention, storages, grad_output, reference = _case(name, dtype)
    runs = mock.patch.object(relative_logit_flash, "flash_forward", wraps=relative_logit_flash.flash_forward)
    with kernel_mode("on"), deterministic_algorithms():
        triton = _errors(_output_and_gradients(attention, storages, grad_output, dtype), reference)
        with kernel_mode("1", FLASH_KNOB), runs as ran:
            got = _output_and_gradients(attention, storages, grad_output, dtype)
            again = _output_and_gradients(attention, storages, grad_output, dtype)
    padded = CASES[name][5] != 0
    assert ran.call_count == (0 if padded else 2), f"the band forward ran {ran.call_count} times in two calls"
    errors = _errors(got, reference)
    for tensor_name, error in errors.items():
        log(f"  {name}, {dtype}, {tensor_name}: band forward {error:.2e}, Triton forward {triton[tensor_name]:.2e}")
        assert error < TOLERANCE[dtype], f"{tensor_name} is {error:.2e} from fp64"
        assert error <= FLASH_ERROR_BOUND * triton[tensor_name], f"{tensor_name} is over the Triton forward's error"
    for tensor_name, tensor in got.items():
        assert torch.equal(tensor, again[tensor_name]), f"a second call's {tensor_name} differs"


def check_flash_forward_faster_than_triton() -> None:
    """bf16 at Inkling-2-Mini's heads over 8,192 tokens of four documents, on a sliding and a full layer: one call's
    forward."""
    length, documents = 8192, (2048,) * 4
    views = _layer_views(_storages(1, length, MINI, torch.bfloat16, seed=7))
    position_ids = _position_ids(length, documents)
    for window in (1024, None):
        attention = _through_adapter(position_ids, None, window, MINI[2] ** -0.5)
        times = {}
        for flash in ("1", "0"):
            with kernel_mode("on"), kernel_mode(flash, FLASH_KNOB), torch.no_grad():
                times[flash] = _milliseconds(lambda attention=attention: attention(*views))
        log(f"  window {window}: band forward {times['1']:.2f} ms, Triton forward {times['0']:.2f} ms")
        assert times["1"] < times["0"], f"window {window}: the band forward is no faster than the Triton forward"


def check_flash_forward_replays_from_a_cuda_graph() -> None:
    """The band forward captured in a CUDA graph and replayed over new inputs gives the eager call's bits."""
    length = 2048
    storages = _storages(1, length, MINI, torch.bfloat16, seed=3)
    views = _layer_views(storages)
    attention = _through_adapter(_position_ids(length, (700, 1348)), None, 1024, MINI[2] ** -0.5)
    graph = torch.cuda.CUDAGraph()
    with kernel_mode("on"), kernel_mode("1", FLASH_KNOB), torch.no_grad():
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            attention(*views)
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(graph):
            captured = attention(*views)
        before = attention(*views).clone()
        for name, tensor in _storages(1, length, MINI, torch.bfloat16, seed=4).items():
            storages[name].copy_(tensor)
        graph.replay()
        expected = attention(*views)
    assert not torch.equal(before, expected), "premise: the new inputs change the output"
    assert torch.equal(captured, expected), "the replayed band forward differs from the eager call on its inputs"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNELS)


def _forget_compiled_kernels() -> None:
    """Every binary of the three passes and every noted variant forgotten, so a count after this starts from nothing."""
    for fn in _KERNELS:
        fn.device_caches.clear()
    kernel._compiled_variants.clear()


def _step(
    batch: int, length: int, padded: bool, misaligned: bool = False, far_keys: bool = False, flash: bool = False
) -> None:
    """One call at Inkling-2-Mini's heads in the layers' layout, forward and backward: two documents, or one whose keys
    past the extent run apart under ``far_keys``; with ``flash``, the forward of a batch without padding on
    FlashAttention 4's band kernel."""
    leaves = {
        name: tensor.requires_grad_() for name, tensor in _storages(batch, length, MINI, torch.bfloat16, 0).items()
    }
    query, key, value, relative, sinks = _layer_views(leaves)
    if misaligned:
        flat = torch.randn(query.numel() + 1, device="cuda", dtype=torch.bfloat16)
        query = flat[1:].view(batch, length, MINI[0], MINI[2]).transpose(1, 2).requires_grad_()
    position_ids = _position_ids(length, None if far_keys else (length // 2, length - length // 2))
    padding_mask = _padding_mask(batch, length, length // 3) if padded else None
    first, last, valid = adapter._batch_reach(position_ids, padding_mask, MINI[3], batch, length)
    out = kernel.relative_logit_attention(
        query, key, value, relative, sinks, first, last, valid, MINI[2] ** -0.5, far_keys=far_keys,
        flash_forward=flash and not padded,
    )  # fmt: skip
    out.float().square().mean().backward()


def _steps(flash: bool = False) -> None:
    for batch in (1, 2):
        for length in STEP_LENGTHS:
            for padded in (False, True):
                _step(batch, length, padded, flash=flash)
    for length in (37, 513):
        _step(1, length, padded=False, misaligned=True, flash=flash)
    for batch in (1, 2):
        for length in (2049, 4100):
            _step(batch, length, padded=False, far_keys=True, flash=flash)


def check_no_compile_after_the_warm_up() -> None:
    _forget_compiled_kernels()
    device = torch.device("cuda", torch.cuda.current_device())
    heads, kv_heads, dim, extent = MINI
    kernel.warm_relative_logit_kernels(device, torch.bfloat16, heads, kv_heads, dim, extent, heads * extent)
    warm, variants = _compiled_binaries(), kernel.compiled_variants()
    assert warm > 0, "the warm-up compiled nothing"
    _steps()
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    assert kernel.compiled_variants() == variants, "a step noted a variant the warm-up did not cover"


def check_flash_forward_compiles_nothing_after_the_warm_up() -> None:
    """The warm-up compiles the band forward, and steps over every length, batch, padding and far keys after it run it
    and compile no binary of either kernel."""
    _forget_compiled_kernels()
    relative_logit_flash._compiled.clear()
    device = torch.device("cuda", torch.cuda.current_device())
    heads, kv_heads, dim, extent = MINI
    kernel.warm_relative_logit_kernels(
        device, torch.bfloat16, heads, kv_heads, dim, extent, heads * extent, flash_forward=True
    )
    warm, variants = _compiled_binaries(), kernel.compiled_variants()
    assert len(relative_logit_flash._compiled) == 1, (
        f"the warm-up built {len(relative_logit_flash._compiled)} launches"
    )
    runs = mock.patch.object(relative_logit_flash, "flash_forward", wraps=relative_logit_flash.flash_forward)
    compiles = mock.patch.object(relative_logit_flash, "_compile", wraps=relative_logit_flash._compile)
    with runs as ran, compiles as compiled:
        _steps(flash=True)
    assert ran.call_count > 0, "premise: the steps ran the band forward"
    assert compiled.call_count == 0, f"the steps compiled {compiled.call_count} band forwards"
    relative_logit_flash._compiled.clear()
    with compiles as compiled:
        _step(1, 512, padded=False, flash=True)
    assert compiled.call_count == 1, "negative control: a step after a forgotten compile compiles again"
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    assert kernel.compiled_variants() == variants, "a step noted a variant the warm-up did not cover"


def check_a_removed_warm_up_is_caught_by_the_count() -> None:
    """Negative control: with no warm-up, the first steps compile, so the count above would fail."""
    _forget_compiled_kernels()
    _steps()
    assert _compiled_binaries() > 0


def check_a_warmed_model_compiles_nothing_in_its_first_steps(family: str) -> None:
    """The tiny bf16 model warmed as the load path warms it, then training and scoring on a packed row, a padded batch
    and a plain row."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    model = model.to("cuda", torch.bfloat16).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    generator = torch.Generator(device="cuda").manual_seed(1)

    def ids(*shape) -> torch.Tensor:
        return torch.randint(3, model.config.vocab_size, shape, device="cuda", generator=generator)

    padded_ids = ids(3, 200)
    attention_mask = torch.ones_like(padded_ids)
    attention_mask[1, :9] = 0
    rows = (
        {"input_ids": ids(1, 301), "position_ids": _position_ids(301, (150, 111, 40))},
        {"input_ids": padded_ids, "attention_mask": attention_mask},
        {"input_ids": ids(1, 77)},
    )
    _forget_compiled_kernels()
    with kernel_mode("on"):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)
        warm, variants = _compiled_binaries(), kernel.compiled_variants()
        assert warm > 0, "the model's warm-up compiled no relative-logit kernel"
        for row in rows:
            for train in (True, False):
                with torch.set_grad_enabled(train):
                    logits = model(**row, use_cache=False).logits
                if train:
                    logits.float().square().mean().backward()
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled in the first steps"
    assert kernel.compiled_variants() == variants, "a step noted a variant the warm-up did not cover"


@gpu_test_main(exact_world_size=1, prefix="relative_logit_attention", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    for name in CASES:
        dtypes = (torch.bfloat16,) if name.startswith("mini") else tuple(TOLERANCE)
        for dtype in dtypes:
            record_check(
                checks, f"fp64[{name}, {dtype}]", lambda name=name, dtype=dtype: check_matches_fp64(name, dtype)
            )
    for name in ("mini, documents, full", *FAR_KEY_CASES):
        record_check(
            checks,
            f"far_keys[{name}]",
            lambda name=name: check_far_keys_run_where_one_document_outruns_two_extents(name),
        )
    record_check(checks, "negative_control", check_a_reference_that_crosses_documents_fails_the_comparison)
    record_check(checks, "bf16_no_further_from_fp64_than_flex", check_bf16_no_further_from_fp64_than_flex)
    record_check(checks, "faster_than_flex", check_faster_than_flex)
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_the_warm_up)
    record_check(checks, "no_warm_up_compiles_in_a_step", check_a_removed_warm_up_is_caught_by_the_count)
    for family in ("inkling2_text", "inkling2_loop_text"):
        record_check(
            checks,
            f"warmed_model[{family}]",
            lambda family=family: check_a_warmed_model_compiles_nothing_in_its_first_steps(family),
        )
    record_check(checks, "flash_runs_here", check_flash_forward_runs_here)
    for name, dtype in FLASH_CASES:
        record_check(
            checks,
            f"flash_fp64[{name}, {dtype}]",
            lambda name=name, dtype=dtype: check_flash_forward_matches_fp64(name, dtype),
        )
    record_check(checks, "flash_faster_than_triton", check_flash_forward_faster_than_triton)
    record_check(checks, "flash_cuda_graph_replay", check_flash_forward_replays_from_a_cuda_graph)
    record_check(checks, "flash_no_compile_after_warm_up", check_flash_forward_compiles_nothing_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    heads, kv_heads, dim, _ = MINI
    unsupported = kernel.relative_logit_attention_unsupported(
        torch.bfloat16, torch.device("cuda"), dim, heads, kv_heads
    )
    if unsupported is not None:
        log(f"SKIP: {unsupported}")
        sys.exit(0)
    run()
