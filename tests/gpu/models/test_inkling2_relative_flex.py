#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``, on the relative-logit kernel where it runs and on FlexAttention elsewhere:
the tiny model's logits and parameter gradients match the eager path on a batch whose rows outrun the sliding window and
the relative extent and one of which is left-padded, at 48 and at 300 tokens; a packed row of three documents scores
each document as that document alone, in its logits and its gradients; the tiny Inkling-2-Mini, whose looped layers run
three times, does both at 48 tokens; one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster
and in less memory than eager; at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than
the bf16 eager attention's; one bf16 call over a padded batch scores each row as that row alone; and under reentrant
checkpointing, a recompute that takes back its first pass's attention output runs no forward kernel and gives the
logits and gradients of one that runs it again, bit for bit, on both families, in fp32 and in bf16, where the full
attention runs its far keys on FlashAttention 3 or 4; with the relative logits recomputed for the kernel's backward, a
bf16 step of either family, unchecked or checkpointed, holds none of them at its backward and keeps its logits and
gradients bit for bit."""

import contextlib
import os
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels import relative_logit_attention as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.loops import layer_passes
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages, recorded_relative_logits, relative_logit_recompute
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"{INKLING2_RELATIVE_FLEX} {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes the device's tiles, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(
            f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, "
            f"{INKLING2_RELATIVE_FLEX} {errors['flex'][name]:.2e}"
        )
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def check_batch_rows_are_the_rows_alone() -> None:
    """bf16 at Inkling-2-Mini's head shape (24 query and 8 KV heads of 128, relative extent 1024), three rows of 1,500
    tokens, one left-padded: the one kernel call over the batch gives each row the output and gradients that row
    gets called alone, bit for bit."""
    heads, kv_heads, head_dim, extent, length, batch = 24, 8, 128, 1024, 1500, 3
    generator = torch.Generator(device=DEV).manual_seed(5)
    shapes = {
        "query": (batch, heads, length, head_dim),
        "key": (batch, kv_heads, length, head_dim),
        "value": (batch, kv_heads, length, head_dim),
        # Laid out as the relative-logits patch emits it, [batch, q_len, heads, rel_extent] transposed.
        "relative": (batch, length, heads, extent),
        "sinks": (batch, heads, length, 1),
    }
    inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator)
        for name, shape in shapes.items()
    }
    attention_mask = torch.ones(batch, length, dtype=torch.long, device=DEV)
    attention_mask[1, :300] = 0
    grad_output = torch.randn(batch, length, heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=generator)

    def output_and_gradients(rows: slice) -> dict[str, torch.Tensor]:
        leaves = {name: tensor[rows].clone().requires_grad_() for name, tensor in inputs.items()}
        out, _ = inkling2_relative_flex_attention(
            _Layer(),
            leaves["query"],
            leaves["key"],
            leaves["value"],
            attention_mask[rows],
            scaling=head_dim**-0.5,
            position_bias=leaves["relative"].transpose(1, 2),
            sinks=leaves["sinks"],
        )
        out.backward(grad_output[rows])
        return {"output": out.detach(), **{name: leaf.grad for name, leaf in leaves.items()}}

    together = output_and_gradients(slice(None))
    for row in range(batch):
        alone = output_and_gradients(slice(row, row + 1))
        for name, tensor in alone.items():
            assert torch.equal(tensor, together[name][row : row + 1]), f"row {row}: the batch call's {name} differs"
    log(f"  {batch} rows of {length} tokens: one call over the batch matches each row alone bit for bit")


def _checkpointed_step(model, input_ids, replay: bool):
    """Logits, gradients and forward-kernel launches of one training step under reentrant checkpointing."""
    launches = []
    run_forward = kernel._run_forward

    def counted(*arguments):
        launches.append(arguments[0].shape)
        return run_forward(*arguments)

    with (
        mock.patch.object(kernel, "_run_forward", counted),
        mock.patch.dict(os.environ, {"HALO_RELATIVE_LOGIT_REPLAY": "1" if replay else "0"}),
    ):
        logits, grads = _forward_backward(model, input_ids)
    return logits, grads, len(launches)


@contextlib.contextmanager
def _deterministic_far_keys(dtype: torch.dtype):
    """At 16 bits the full attention's far keys run on FlashAttention 3 or 4, whose gradients repeat bit for bit only
    under deterministic algorithms; yields the merge's mock, to count the calls that took them."""
    with mock.patch.object(kernel, "_merge_far_keys", wraps=kernel._merge_far_keys) as merges:
        if dtype == torch.float32:
            yield merges
            return
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            yield merges
        finally:
            torch.use_deterministic_algorithms(False)


def check_recompute_replays_the_attention(family: str, dtype: torch.dtype) -> None:
    model = _model(family).to(dtype).train()
    _use(model, INKLING2_RELATIVE_FLEX)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    generator = torch.Generator(device=DEV).manual_seed(3)
    input_ids = torch.randint(3, model.config.vocab_size, (2, SEVERAL_TILES), device=DEV, generator=generator)
    calls = sum(layer_passes(model.config))
    with _deterministic_far_keys(dtype) as merges:
        logits, grads, launches = _checkpointed_step(model, input_ids, replay=True)
        plain_logits, plain_grads, plain_launches = _checkpointed_step(model, input_ids, replay=False)
    assert (merges.call_count > 0) == (dtype != torch.float32), f"{merges.call_count} far-key merges at {dtype}"
    log(f"  {calls} layer calls: {launches} forward launches replayed, {plain_launches} recomputed")
    assert plain_launches == 2 * calls, f"premise: {plain_launches} launches for {calls} recomputed layer calls"
    assert launches == calls, f"{launches} forward launches for {calls} replayed layer calls"
    assert torch.equal(logits, plain_logits), "the replayed step's logits differ"
    assert grads.keys() == plain_grads.keys(), sorted(grads.keys() ^ plain_grads.keys())
    for name, grad in grads.items():
        assert torch.equal(grad, plain_grads[name]), f"{name} gradient differs between replay and recompute"


def _relative_logit_step(model, input_ids):
    """Logits and gradients of one training step, how many relative logits its passes with gradients made, how many
    of them were alive at its backward and how many its backward made again."""
    model.zero_grad(set_to_none=True)
    with recorded_relative_logits() as (made, remade):
        logits = model(input_ids=input_ids, use_cache=False).logits
        alive = sum(logit() is not None for logit in made)
        logits.float().square().mean().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads, len(made), alive, len(remade)


def check_relative_logits_recomputed(family: str, checkpointed: bool) -> None:
    model = _model(family).to(torch.bfloat16).train()
    _use(model, INKLING2_RELATIVE_FLEX)
    if checkpointed:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    generator = torch.Generator(device=DEV).manual_seed(4)
    input_ids = torch.randint(3, model.config.vocab_size, (2, SEVERAL_TILES), device=DEV, generator=generator)
    with _deterministic_far_keys(torch.bfloat16):
        logits, grads, made, alive, remade = _relative_logit_step(model, input_ids)
        with relative_logit_recompute():
            again_logits, again_grads, again_made, again_alive, again_remade = _relative_logit_step(model, input_ids)
    log(
        f"  {made} relative logits: alive at the backward {alive} held, {again_alive} recomputed; made again "
        f"{remade} and {again_remade}"
    )
    assert made == again_made == sum(layer_passes(model.config)), f"{made} relative logits made"
    assert alive == (0 if checkpointed else made) and again_alive == 0, "relative logits alive at the backward"
    assert remade == 0 and again_remade == made, f"{again_remade} of {made} relative logits made again"
    assert torch.equal(logits, again_logits), "recomputing the relative logits changed the logits"
    assert grads.keys() == again_grads.keys(), sorted(grads.keys() ^ again_grads.keys())
    for name, grad in grads.items():
        assert torch.equal(grad, again_grads[name]), f"recomputing the relative logits changed {name}'s gradient"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "batch_rows_are_the_rows_alone", check_batch_rows_are_the_rows_alone)
    for family in ("inkling2_text", "inkling2_loop_text"):
        for dtype in (torch.float32, torch.bfloat16):
            record_check(
                checks,
                f"recompute_replays_the_attention[{family}, {dtype}]",
                lambda family=family, dtype=dtype: check_recompute_replays_the_attention(family, dtype),
            )
        for checkpointed in (False, True):
            record_check(
                checks,
                f"relative_logits_recomputed[{family}, checkpointed={checkpointed}]",
                lambda family=family, checkpointed=checkpointed: check_relative_logits_recomputed(
                    family, checkpointed
                ),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
