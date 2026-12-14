#!/usr/bin/env python
"""``HALO_INKLING2_COMPILE`` on one GPU. At Inkling-2-Mini's width (2304) over its four finished blocks at 8,192 tokens,
the block and message residuals' Triton kernel is the exact residual rounded once on at least 99.99% of outputs, input
and query gradients where the GPU runs fp64 at full rate (Halo's fp32 form is not), elsewhere within its fp32 sums'
error of it, and repeats bit for bit, also with no finished block and on a strided slice of the blocks; the compiled short convolutions at Mini's widths
match Halo's on a packed row and on eight unpacked ones, and Mini's two widths through the one compiled short convolution
keep a static graph each; a tiny Inkling 2 and Inkling-2-Mini step on a packed row matches the eager step to fp32
rounding and repeats bit for bit, and at Mini's dtypes its fused decoder layers match the compiled step bit for bit;
the fused norm kernel matches torch's native norm and its cast bit for bit at Mini's widths, on contiguous and strided
rows, and the fused norms keep each tiny step with native norms bit for bit; the SwiGLU kernel matches the compiled
SwiGLU bit for bit at Mini's width and softcaps, on every bf16 value of gate and up, and keeps each tiny step bit for
bit; over all of them, Mini's step with its messages recomputed for the checkpointed looped layers frees every message
after the forward, bit for bit; and Mini on Halo's EP layers, its routing gradient from the SwiGLU kernel, runs every
recompute's down projection with no GEMM and its result NaN, bit for bit, and none with its convolutions trained;
the block residual's per-query outputs (``HALO_INKLING2_RESIDUAL_SPLIT_GRADIENTS``) keep the unbound residual's output
and gradients bit for bit, on strided gradients too, and each tiny step with fused layers bit for bit."""

import os
import time
import types
from collections.abc import Callable

import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels import attention_residual
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.rms_norm_cast import rms_norm_cast, supports_rms_norm_cast
from halo.kernels.softcapped_swiglu import softcapped_swiglu
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families import inkling2_compiled
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from halo.models.gradient_checkpointing import install_recompute_scopes
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages, message_recompute, recorded_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KNOB = "HALO_INKLING2_COMPILE"
FUSED_LAYERS_KNOB = "HALO_INKLING2_FUSED_LAYERS"
FUSED_NORMS_KNOB = "HALO_INKLING2_FUSED_NORMS"
SWIGLU_KERNEL_KNOB = "HALO_INKLING2_SWIGLU_KERNEL"
# The knobs the unread expert output builds on, set before the EP layers latch the routing gradient.
UNREAD_OUTPUT_KNOBS = (FUSED_LAYERS_KNOB, SWIGLU_KERNEL_KNOB, "HALO_INKLING2_SWIGLU_ROUTING_GRADIENT")
SKIP_UNREAD_KNOB = "HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT"
SPLIT_GRADIENTS_KNOB = "HALO_INKLING2_RESIDUAL_SPLIT_GRADIENTS"
NORM_WIDTHS = (1024, 2304)
# Inkling-2-Mini: hidden 2304, 24 layers in blocks of six, 8 key-value heads of 128 on its full-attention layers.
HIDDEN, BLOCKS, TOKENS = 2304, 4, 8192
KV_HEADS, HEAD_DIM = 8, 128
EXACT_SHARE_MIN = 0.9999
# Of the exact value's largest entry, past the rounding to the output's dtype, where the kernel sums in fp32.
FP32_SUM_ERROR = 1e-6
# fp64 and fp32 rounding of a zero gradient over 1,024 positions of unit-scale inputs.
ZERO_GRADIENT = {torch.float64: 1e-10, torch.float32: 1e-4}
FP32_EXACT_SHARE_MAX = 0.9
# A packed row of 1,024 tokens: documents shorter than the kernel, one of a single token.
CONVOLUTION_DOCUMENTS = (300, 2, 1, 721)
# Rows and positions of each convolution layout: the packed row, and eight rows of one document each.
CONVOLUTION_LAYOUTS = {
    "packed": (1, lambda: torch.cat([torch.arange(length, device=DEV) for length in CONVOLUTION_DOCUMENTS])[None]),
    "rows": (8, lambda: torch.arange(sum(CONVOLUTION_DOCUMENTS), device=DEV).expand(8, -1)),
}
STEP_DOCUMENTS = (7, 2, 1, 14)
FAMILIES = ("inkling2_text", "inkling2_loop_text")
STEP_LOSS_TOLERANCE = 1e-5
# Of a gradient's largest entry: a weight gradient sums every token's product, in another order on each path.
GRAD_TOLERANCE = 1e-4
# Inkling-2-Mini's expert width and SwiGLU softcaps, and the rows one layer routes at the kit row's 16,384 tokens.
EXPERT_WIDTH = 1152
MINI_SOFTCAPS = types.SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
EXPERT_ROWS = 131072


def _exact_share(got: torch.Tensor, exact: torch.Tensor) -> float:
    return (got == exact.to(got.dtype)).double().mean().item()


def _fp32_sum_error(got: torch.Tensor, exact: torch.Tensor) -> float:
    excess = ((got.double() - exact).abs() - exact.abs() * torch.finfo(got.dtype).eps).clamp_min(0)
    return (excess.max() / exact.abs().max().clamp_min(1e-30)).item()


def _assert_matches_fp64(pairs, what: str) -> None:
    """Each ``(got, exact)`` pair is the exact value rounded once on ``EXACT_SHARE_MIN`` of its entries where the kernel
    sums in fp64, else within ``FP32_SUM_ERROR`` of it past its dtype's rounding."""
    if attention_residual._sum_dtype(torch.device(DEV)) == torch.float64:
        shares = [_exact_share(got, want) for got, want in pairs]
        log(f"  {what}: exact on {', '.join(f'{share:.6%}' for share in shares)}")
        assert all(share >= EXACT_SHARE_MIN for share in shares), (what, shares)
        return
    errors = [_fp32_sum_error(got, want) for got, want in pairs]
    log(f"  {what}: fp32 sums, past rounding off by {', '.join(f'{error:.1e}' for error in errors)}")
    assert all(error <= FP32_SUM_ERROR for error in errors), (what, errors)


def _assert_grad_close(grad: torch.Tensor, expected: torch.Tensor, name: str = "") -> None:
    gap, scale = (grad - expected).abs().max(), expected.abs().max().clamp_min(1e-12)
    assert gap <= GRAD_TOLERANCE * scale, f"{name or 'a'} gradient off by {gap:.3e} of a largest entry {scale:.3e}"


def _fp64_residual(block_states, partial, queries, eps):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).double()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (stacked @ queries.double().T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _stacked(output) -> torch.Tensor:
    return torch.stack(output, dim=-2) if isinstance(output, tuple) else output


def _residual_step(call, inputs, probe, wrt=()):
    """``(output, gradients of the inputs and of ``wrt``, ms)`` of one forward and backward."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = _stacked(call(*inputs))
    grads = torch.autograd.grad((output * probe).sum(), (*inputs, *wrt))
    torch.cuda.synchronize()
    return output.detach(), grads, (time.perf_counter() - start) * 1e3


def check_residual_is_exact(kind: str) -> None:
    config = loop_modeling.Inkling2LoopTextConfig(
        **{**TINY_INKLING2_LOOP_TEXT, "hidden_size": HIDDEN, "loop_layer_index_start": 6, "loop_layer_index_end": 18}
    )
    generator = torch.Generator(device=DEV).manual_seed(len(kind))
    if kind == "block":
        module = loop_modeling.Inkling2LoopBlockAttentionResidual(config, num_queries=3).to(DEV)
        extra, halo_forward, read = (), _block_attention_residual_forward, lambda query: query
    else:
        module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).to(DEV)
        extra, halo_forward, read = (5,), _message_attention_residual_forward, lambda query: query[5]
    torch.nn.init.normal_(module.query, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    inputs = (
        torch.randn(1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_(),
        torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_(),
    )
    exact_inputs = [tensor.detach().double().requires_grad_() for tensor in (*inputs, module.query)]
    exact = _fp64_residual(*exact_inputs[:2], read(exact_inputs[2]), module.norm.eps)
    probe = torch.randn(exact.shape, device=DEV, generator=generator)
    exact_grads = torch.autograd.grad((exact * probe.double()).sum(), exact_inputs)

    query = (module.query,)
    compiled = [_residual_step(lambda *states: module(*states, *extra), inputs, probe, query) for _ in range(3)]
    fp32 = _residual_step(lambda *states: halo_forward(module, *states, *extra), inputs, probe, query)
    output, grads, _ = compiled[-1]
    control = _exact_share(fp32[0], exact)
    log(
        f"  {kind} residual, {TOKENS:,} tokens fwd+bwd: kernel {compiled[-1][2]:.1f} ms; Halo fp32 {fp32[2]:.1f} ms, "
        f"exact on {control:.2%}"
    )
    _assert_matches_fp64([(output, exact), *zip(grads, exact_grads, strict=True)], f"{kind} residual")
    assert control < FP32_EXACT_SHARE_MAX, f"the control matched the exact value on {control:.2%}"
    torch.testing.assert_close(output, fp32[0], rtol=1e-5, atol=1e-5)
    for repeat in compiled[:-1]:
        assert torch.equal(repeat[0], output), "a repeat changed the residual"
        assert all(torch.equal(a, b) for a, b in zip(repeat[1], grads, strict=True)), "a repeat changed a gradient"


def check_residual_layouts() -> None:
    """The kernel over no finished block (a model's first block residual) and over a slice of every other finished
    block (strides the decoder's ``block_states[..., k:, :]`` slices also carry), with four queries. A softmax over one
    block is constant, so with no finished block the queries' gradient is zero but for the rounding of the kernel's
    sums."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    tokens = 1024
    queries = torch.randn(4, HIDDEN, device=DEV, generator=generator).requires_grad_()
    stack = torch.randn(1, tokens, 2 * BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    for name, blocks in (("no block", stack[..., :0, :]), ("strided slice", stack[..., ::2, :])):
        inputs = (
            blocks.clone().requires_grad_() if blocks.numel() == 0 else blocks.detach().requires_grad_(),
            torch.randn(1, tokens, HIDDEN, device=DEV, generator=generator).requires_grad_(),
        )
        assert name == "no block" or not inputs[0].is_contiguous()
        exact_inputs = [tensor.detach().double().requires_grad_() for tensor in (*inputs, queries)]
        exact = _fp64_residual(*exact_inputs, 1e-6)
        probe = torch.randn(exact.shape, device=DEV, generator=generator)
        exact_grads = torch.autograd.grad((exact * probe.double()).sum(), exact_inputs, allow_unused=True)
        output, grads, _ = _residual_step(
            lambda *states: attention_residual.attend_over_blocks(*states, queries, 1e-6), inputs, probe, (queries,)
        )
        if name == "no block":
            gap = grads[2].abs().max().item()
            zero = ZERO_GRADIENT[attention_residual._sum_dtype(torch.device(DEV))]
            assert gap <= zero, f"a softmax over one block gave the queries a gradient of {gap:.3e}"
            grads, exact_grads = grads[:2], exact_grads[:2]
        pairs = [(output, exact), *((g, e) for g, e in zip(grads, exact_grads, strict=True) if g.numel())]
        _assert_matches_fp64(pairs, f"residual over {name}")


def check_residual_split_gradients_bit_for_bit() -> None:
    """Two and three queries over a strided slice of the blocks: the per-query outputs against the unbound residual,
    output and every gradient, one query's gradient a strided view."""
    generator = torch.Generator(device=DEV).manual_seed(5)
    tokens = 1024
    stack = torch.randn(1, tokens, 2 * BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    blocks = stack[..., ::2, :].detach().requires_grad_()
    partial = torch.randn(1, tokens, HIDDEN, device=DEV, generator=generator).requires_grad_()
    for count in (2, 3):
        queries = torch.randn(count, HIDDEN, device=DEV, generator=generator).requires_grad_()
        wide = torch.randn(1, tokens, 2 * HIDDEN, device=DEV, generator=generator)
        probes = [torch.randn(1, tokens, HIDDEN, device=DEV, generator=generator) for _ in range(count - 1)]
        probes.insert(1, wide[..., ::2])
        assert not probes[1].is_contiguous(), "premise: one strided gradient"
        inputs = (blocks, partial, queries)
        expected = attention_residual.attend_over_blocks(blocks, partial, queries, 1e-6).unbind(-2)
        expected_grads = torch.autograd.grad(expected, inputs, probes)
        got = attention_residual.attend_over_blocks_per_query(blocks, partial, queries, 1e-6)
        got_grads = torch.autograd.grad(got, inputs, probes)
        assert all(torch.equal(a, b) for a, b in zip(got, expected, strict=True)), (
            f"{count} queries: an output differs"
        )
        for name, a, b in zip(("blocks", "partial", "queries"), got_grads, expected_grads, strict=True):
            assert torch.equal(a, b), f"{count} queries: the {name} gradient differs"
    log("  per-query residual outputs: outputs and gradients bit for bit PASS")


def check_split_gradient_steps_bit_for_bit() -> None:
    """Each tiny model at Mini's dtypes through the fused layers, with and without the per-query residual outputs:
    the same loss and gradients, and the per-query residual runs."""
    calls = []
    per_query = attention_residual.attend_over_blocks_per_query

    def counting(*args, **kwargs):
        calls.append(1)
        return per_query(*args, **kwargs)

    for family in FAMILIES:
        model = _tiny_at_mini_dtypes(family)
        loss, grads = _step(model)
        os.environ[SPLIT_GRADIENTS_KNOB] = "1"
        attention_residual.attend_over_blocks_per_query = counting
        try:
            split_loss, split_grads = _step(model)
        finally:
            attention_residual.attend_over_blocks_per_query = per_query
            del os.environ[SPLIT_GRADIENTS_KNOB]
        differ = [name for name, grad in grads.items() if not torch.equal(grad, split_grads[name])]
        log(
            f"  {family} per-query residual: loss {split_loss.item():.8f} against {loss.item():.8f}, {len(differ)} differ"
        )
        assert torch.equal(loss, split_loss), f"{family}: the per-query residual changed the loss"
        assert grads.keys() == split_grads.keys() and not differ, f"{family}: gradients that changed: {differ}"
    assert calls, "premise: a block residual with several queries ran"


def _convolution(kind: str, rows: int):
    generator = torch.Generator(device=DEV).manual_seed(7)
    if kind == "short":
        module = loop_modeling.Inkling2LoopShortConvolution(HIDDEN, 4, layer_idx=0, conv_idx=0).to(DEV)
        torch.nn.init.normal_(module.conv1d.weight, generator=generator)
        return module, HIDDEN, None
    width = KV_HEADS * HEAD_DIM
    module = loop_modeling.Inkling2LoopDynamicShortConvolution(width, HIDDEN, KV_HEADS, 4, 0, 0).to(DEV)
    torch.nn.init.normal_(module.static_weight, generator=generator)
    torch.nn.init.normal_(module.weight_proj.weight, std=0.02, generator=generator)
    dynamic_input = torch.randn(rows, sum(CONVOLUTION_DOCUMENTS), HIDDEN, device=DEV, generator=generator)
    return module, width, dynamic_input.requires_grad_()


def _convolution_step(module, forward, hidden, dynamic_input, positions):
    """``(output, gradients, ms)`` of one forward and backward."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    module.document_positions = positions
    try:
        output = forward(module, hidden, dynamic_input)
    finally:
        module.document_positions = None
    inputs = [hidden, *(() if dynamic_input is None else (dynamic_input,)), *module.parameters()]
    probe = torch.linspace(-1.0, 1.0, output.numel(), device=DEV).view_as(output)
    grads = torch.autograd.grad((output * probe).sum(), inputs)
    torch.cuda.synchronize()
    return output.detach(), grads, (time.perf_counter() - start) * 1e3


def check_convolution(kind: str, layout: str, halo_forward) -> None:
    owner = (
        loop_modeling.Inkling2LoopShortConvolution
        if kind == "short"
        else loop_modeling.Inkling2LoopDynamicShortConvolution
    )
    rows, build_positions = CONVOLUTION_LAYOUTS[layout]
    module, width, dynamic_input = _convolution(kind, rows)
    hidden = torch.randn(rows, sum(CONVOLUTION_DOCUMENTS), width, device=DEV).requires_grad_()
    positions = build_positions()
    halo = [_convolution_step(module, halo_forward, hidden, dynamic_input, positions) for _ in range(3)]
    expected, expected_grads, _ = halo[-1]
    runs = [_convolution_step(module, owner.forward, hidden, dynamic_input, positions) for _ in range(3)]
    output, grads, _ = runs[-1]
    log(f"  {kind} {layout}: compiled {runs[-1][2]:.2f} ms, Halo {halo[-1][2]:.2f} ms")
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        _assert_grad_close(grad, expected_grad)
    assert torch.equal(runs[1][0], output) and all(
        torch.equal(a, b) for a, b in zip(runs[1][1], grads, strict=True)
    ), "a repeat changed the convolution"


def check_convolution_widths_static() -> None:
    """Both of Mini's widths through the one compiled short convolution, a graph each: a seen width compiles nothing
    more and a third width compiles its own, where a width dynamo had turned symbolic would serve it from a graph it
    has."""
    owner = loop_modeling.Inkling2LoopShortConvolution
    frames = torch._dynamo.utils.counters["frames"]
    tokens = sum(CONVOLUTION_DOCUMENTS)

    def forward_backward(width: int) -> None:
        module = owner(width, 4, layer_idx=0, conv_idx=0).to(DEV)
        hidden = torch.randn(1, tokens, width, device=DEV, requires_grad=True)
        module.document_positions = torch.arange(tokens, device=DEV)[None]
        try:
            output = owner.forward(module, hidden)
        finally:
            module.document_positions = None
        output.sum().backward()

    for width in (HIDDEN, KV_HEADS * HEAD_DIM) * 2:
        forward_backward(width)
    compiled = frames["ok"]
    forward_backward(HIDDEN)
    assert frames["ok"] == compiled, "a width the convolution had seen compiled again"
    forward_backward(KV_HEADS * HEAD_DIM // 2)
    assert frames["ok"] > compiled, "a new width ran on a graph whose width is symbolic"


def _tiny(family: str):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    if family == "inkling2_loop_text":
        excite_messages(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.to(DEV).train()


def _step(model, after_forward: Callable[[], None] | None = None):
    """Loss and gradients of one packed row under reentrant checkpointing, which runs every compiled forward without
    and with grad; ``after_forward`` runs between the forward and the backward."""
    vocab = model.config.vocab_size
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, vocab, (1, sum(STEP_DOCUMENTS)), device=DEV, generator=generator)
    position_ids = torch.cat([torch.arange(length, device=DEV) for length in STEP_DOCUMENTS])[None]
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=input_ids, position_ids=position_ids, labels=input_ids).loss
    if after_forward is not None:
        after_forward()
    loss.backward()
    return loss.detach(), {
        name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None
    }


def check_step_matches_eager(model, eager) -> None:
    eager_loss, eager_grads = eager
    loss, grads = _step(model)
    repeat_loss, repeat_grads = _step(model)
    log(f"  loss eager {eager_loss.item():.8f}, compiled {loss.item():.8f}")
    torch.testing.assert_close(loss, eager_loss, rtol=STEP_LOSS_TOLERANCE, atol=0)
    assert grads.keys() == eager_grads.keys()
    for name, grad in grads.items():
        _assert_grad_close(grad, eager_grads[name], name)
    assert torch.equal(repeat_loss, loss), "a repeat changed the loss"
    assert all(torch.equal(repeat_grads[name], grad) for name, grad in grads.items()), "a repeat changed a gradient"


def _tiny_at_mini_dtypes(family: str):
    """The tiny model in bf16 with the short convolutions after attention and the MLP in fp32, as Mini loads."""
    model = _tiny(family).to(torch.bfloat16)
    for layer in model.model.layers:
        layer.post_attention_convolution.float()
        layer.post_mlp_convolution.float()
    return model


def check_fused_layers_bit_for_bit() -> None:
    """``HALO_INKLING2_FUSED_LAYERS`` over the compiled glue: each tiny model's step at Mini's dtypes runs every decoder
    layer through the fused glue and keeps its loss and every gradient bit for bit."""
    models = {family: _tiny_at_mini_dtypes(family) for family in FAMILIES}
    compiled = {family: _step(model) for family, model in models.items()}
    os.environ[FUSED_LAYERS_KNOB] = "1"
    try:
        inkling2_compiled.patch_inkling2_compiled_forwards()
    finally:
        del os.environ[FUSED_LAYERS_KNOB]
    tail = inkling2_compiled._FusedGlue.tail
    for family, model in models.items():
        layers = {type(layer) for layer in model.model.layers}
        fused = dict.fromkeys(layers, False)

        def recording_tail(glue, layer, *args, fused=fused, **kwargs):
            fused[type(layer)] = True
            return tail(glue, layer, *args, **kwargs)

        inkling2_compiled._FusedGlue.tail = recording_tail
        try:
            loss, grads = _step(model)
        finally:
            inkling2_compiled._FusedGlue.tail = tail
        unfused = [layer.__name__ for layer, hit in fused.items() if not hit]
        assert not unfused, f"{family}: layers that ran upstream's forward: {unfused}"
        compiled_loss, compiled_grads = compiled[family]
        differ = [name for name, grad in grads.items() if not torch.equal(grad, compiled_grads[name])]
        log(
            f"  {family} fused layers: loss {loss.item():.8f}, compiled {compiled_loss.item():.8f}, {len(differ)} differ"
        )
        assert torch.equal(loss, compiled_loss), f"{family}: the fused layers changed the loss"
        assert grads.keys() == compiled_grads.keys() and not differ, f"{family}: gradients that changed: {differ}"


def _norm_step(norm, hidden_states, weight, grad):
    """``(output, input gradient, weight gradient)`` of one forward and backward."""
    hidden_states = hidden_states.detach().requires_grad_()
    weight.grad = None
    output = norm(hidden_states, weight)
    output.backward(grad)
    return output.detach(), hidden_states.grad, weight.grad


def check_rms_norm_cast_bit_for_bit() -> None:
    """The fused norm against ``F.rms_norm(x, w.float()).to(bf16)``, torch's native weighted norm and its cast, at Mini's
    widths on contiguous rows and on one of three interleaved rows, as a three-query residual is read: output, input
    and weight gradients bit for bit. A contiguous input off 16 bytes, which torch sums another way, is not taken."""
    generator = torch.Generator(device=DEV).manual_seed(0)

    def eager(hidden_states, weight):
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight.float(), 1e-6).to(torch.bfloat16)

    def fused(hidden_states, weight):
        assert supports_rms_norm_cast(hidden_states, weight)
        return rms_norm_cast(hidden_states, weight, 1e-6, torch.bfloat16)

    for width in NORM_WIDTHS:
        stack = torch.randn(2, 700, 3, width, device=DEV, generator=generator) * 20
        weight = (torch.randn(width, device=DEV, generator=generator) * 0.2 + 1).to(torch.bfloat16).requires_grad_()
        grad = torch.randn(2, 700, width, device=DEV, generator=generator).to(torch.bfloat16)
        for layout, hidden_states in (("contiguous", stack[:, :, 0].contiguous()), ("strided", stack[:, :, 1])):
            expected, got = (
                _norm_step(eager, hidden_states, weight, grad),
                _norm_step(fused, hidden_states, weight, grad),
            )
            differ = [
                name
                for name, a, b in zip(("output", "input grad", "weight grad"), got, expected, strict=True)
                if not torch.equal(a, b)
            ]
            log(f"  width {width} {layout}: {len(differ)} of 3 differ")
            assert not differ, f"width {width} {layout}: {differ} differ from torch's norm"
        offset = stack.flatten()[1 : 1 + 4 * width].view(4, width)
        assert not supports_rms_norm_cast(offset, weight), "took a contiguous input off 16 bytes"


def _with_native_norms(model):
    """``model`` with Inkling 2's weighted norm on torch's fused ``F.rms_norm``, as Halo's Liger spec loads it."""
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model.config.model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"rms_norm": True})
    return model


def check_fused_norms_bit_for_bit() -> None:
    """``HALO_INKLING2_FUSED_NORMS`` over the fused layers: each tiny model's step at Mini's dtypes with native norms
    runs its weighted norms through the fused kernel and keeps its loss and every gradient bit for bit."""
    models = {family: _with_native_norms(_tiny_at_mini_dtypes(family)) for family in FAMILIES}
    unfused = {family: _step(model) for family, model in models.items()}
    os.environ[FUSED_NORMS_KNOB] = os.environ[FUSED_LAYERS_KNOB] = "1"
    try:
        inkling2_compiled.patch_inkling2_compiled_forwards()
    finally:
        del os.environ[FUSED_NORMS_KNOB], os.environ[FUSED_LAYERS_KNOB]
    calls = []

    def counting_norm(*args, **kwargs):
        calls.append(None)
        return rms_norm_cast(*args, **kwargs)

    inkling2_compiled.rms_norm_cast = counting_norm
    try:
        for family, model in models.items():
            calls.clear()
            loss, grads = _step(model)
            unfused_loss, unfused_grads = unfused[family]
            differ = [name for name, grad in grads.items() if not torch.equal(grad, unfused_grads[name])]
            log(f"  {family} fused norms: {len(calls)} kernel calls, loss {loss.item():.8f}, {len(differ)} differ")
            assert len(calls) >= 2 * len(model.model.layers), f"{family}: {len(calls)} fused norm calls"
            assert torch.equal(loss, unfused_loss), f"{family}: the fused norms changed the loss"
            assert grads.keys() == unfused_grads.keys() and not differ, f"{family}: gradients that changed: {differ}"
    finally:
        inkling2_compiled.rms_norm_cast = rms_norm_cast


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal bit for bit, NaNs included."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _swiglu_step(module, gate_up, grad):
    """``(output, gate_up gradient)`` of the SwiGLU over ``gate_up``'s halves as the experts split them."""
    gate_up = gate_up.detach().requires_grad_()
    output = module(*gate_up.chunk(2, dim=-1))
    output.backward(grad)
    return output.detach(), gate_up.grad


def _every_value_rows(dtype, half: int, generator) -> torch.Tensor:
    """Rows whose gate (``half`` 0) or up (1) holds every 16-bit pattern of ``dtype``, the other half random."""
    patterns = torch.arange(-(2**15), 2**15, dtype=torch.int32, device=DEV).to(torch.int16).view(dtype)
    rows = -(-patterns.numel() // EXPERT_WIDTH)
    gate_up = (torch.randn(rows, 2 * EXPERT_WIDTH, device=DEV, generator=generator) * 4).to(dtype)
    halves = gate_up.view(rows, 2, EXPERT_WIDTH)
    halves[:, half] = patterns.repeat(2)[: rows * EXPERT_WIDTH].view(rows, EXPERT_WIDTH)
    return gate_up


def _swiglu_kernel_on():
    os.environ[SWIGLU_KERNEL_KNOB] = "1"
    try:
        inkling2_compiled.patch_inkling2_compiled_forwards()
    finally:
        del os.environ[SWIGLU_KERNEL_KNOB]
    calls = []

    def counting_swiglu(*args):
        calls.append(None)
        return softcapped_swiglu(*args)

    inkling2_compiled.softcapped_swiglu = counting_swiglu
    return calls


def _swiglu_kernel_off():
    inkling2_compiled.softcapped_swiglu = softcapped_swiglu
    inkling2_compiled.patch_inkling2_compiled_forwards()


def check_softcapped_swiglu_bit_for_bit() -> None:
    """The SwiGLU kernel against the compiled SwiGLU at Mini's width and softcaps, output and ``gate_up`` gradient bit
    for bit: on a 16,384-token layer's rows in bf16, on rows holding every bf16 value as gate and as up, and in fp16
    and fp32. Halves of two tensors, and of a slice of a wider tensor, run the compiled forward."""
    generator = torch.Generator(device=DEV).manual_seed(0)
    module = loop_modeling.Inkling2LoopSoftcappedSwiGLU(MINI_SOFTCAPS).to(DEV)

    def rows(count, dtype):
        return (torch.randn(count, 2 * EXPERT_WIDTH, device=DEV, generator=generator) * 4).to(dtype)

    cases = {
        "bf16 layer": rows(EXPERT_ROWS, torch.bfloat16),
        "every bf16 gate": _every_value_rows(torch.bfloat16, 0, generator),
        "every bf16 up": _every_value_rows(torch.bfloat16, 1, generator),
        "fp16": rows(4096, torch.float16),
        "fp32": rows(4096, torch.float32),
    }
    grads = {
        name: torch.randn(len(gate_up), EXPERT_WIDTH, device=DEV, generator=generator).to(gate_up.dtype)
        for name, gate_up in cases.items()
    }
    compiled = {name: _swiglu_step(module, gate_up, grads[name]) for name, gate_up in cases.items()}
    calls = _swiglu_kernel_on()
    try:
        for name, gate_up in cases.items():
            calls.clear()
            got = _swiglu_step(module, gate_up, grads[name])
            differ = [
                part
                for part, a, b in zip(("output", "gradient"), got, compiled[name], strict=True)
                if not _same_bits(a, b)
            ]
            log(f"  {name}: {len(calls)} kernel calls, {len(differ)} of 2 differ")
            assert calls, f"{name}: the kernel did not run"
            assert not differ, f"{name}: the {differ} differ from the compiled SwiGLU's"
        gate_up = cases["fp16"]
        apart = [half.contiguous() for half in gate_up.chunk(2, dim=-1)]
        wider = torch.cat([gate_up, gate_up[:, :2]], dim=-1)[:, : 2 * EXPERT_WIDTH].chunk(2, dim=-1)
        calls.clear()
        for halves in (apart, wider):
            assert _same_bits(module(*halves), compiled["fp16"][0])
        assert not calls, "the kernel took halves that are not the two halves of one tensor"
    finally:
        _swiglu_kernel_off()


def check_swiglu_kernel_step_bit_for_bit() -> None:
    """``HALO_INKLING2_SWIGLU_KERNEL``: each tiny model's step at Mini's dtypes runs every expert SwiGLU on the kernel
    and keeps its loss and every gradient bit for bit."""
    models = {family: _tiny_at_mini_dtypes(family) for family in FAMILIES}
    compiled = {family: _step(model) for family, model in models.items()}
    calls = _swiglu_kernel_on()
    try:
        for family, model in models.items():
            swiglus = sum(type(module).__name__.endswith("SoftcappedSwiGLU") for module in model.modules())
            calls.clear()
            loss, grads = _step(model)
            compiled_loss, compiled_grads = compiled[family]
            differ = [name for name, grad in grads.items() if not torch.equal(grad, compiled_grads[name])]
            log(f"  {family} SwiGLU kernel: {len(calls)} calls over {swiglus} modules, {len(differ)} differ")
            assert len(calls) >= swiglus > 0, f"{family}: {len(calls)} kernel calls over {swiglus} SwiGLU modules"
            assert torch.equal(loss, compiled_loss), f"{family}: the SwiGLU kernel changed the loss"
            assert grads.keys() == compiled_grads.keys() and not differ, f"{family}: gradients that changed: {differ}"
    finally:
        _swiglu_kernel_off()


def _message_step(model):
    """``_step``'s loss and gradients, the messages the forward read, and how many were alive at its backward."""
    alive = []
    with recorded_messages() as messages:
        loss, grads = _step(model, lambda: alive.append(sum(message() is not None for message in messages)))
    return loss, grads, len(messages), alive[0]


def check_message_recompute_bit_for_bit() -> None:
    """``HALO_INKLING2_MESSAGE_RECOMPUTE`` over the other knobs: the tiny Mini step at Mini's dtypes with native norms,
    every layer checkpointed, frees every message after the forward and keeps its loss and every gradient bit for
    bit."""
    model = _with_native_norms(_tiny_at_mini_dtypes("inkling2_loop_text"))
    loss, grads, made, alive = _message_step(model)
    with message_recompute():
        recomputed_loss, recomputed_grads, recomputed_made, recomputed_alive = _message_step(model)
    differ = [name for name, grad in recomputed_grads.items() if not torch.equal(grad, grads[name])]
    log(
        f"  messages alive at the backward: {alive} of {made} held, {recomputed_alive} recomputed; {len(differ)} differ"
    )
    assert made == recomputed_made > 0 and alive == made and recomputed_alive == 0
    assert torch.equal(recomputed_loss, loss), "recomputing the messages changed the loss"
    assert recomputed_grads.keys() == grads.keys() and not differ, f"gradients that changed: {differ}"


def _mini_on_ep_layers():
    """The tiny Mini at Mini's dtypes with each MoE block on Halo's EP layer at EP1 and the attention alone trained, as
    the kit row trains its adapters."""
    model = _tiny_at_mini_dtypes("inkling2_loop_text")
    for layer in model.model.layers:
        if type(layer.mlp).__name__.endswith("SparseMoeBlock"):
            ep_layer = stubbed_rank_ep_layer(EPInkling2LoopMoELayer, layer.mlp, 1, 1, 0, grouped=True)
            # At EP1 the dispatcher passes the tokens through, as on the kit row.
            ep_layer.dispatcher = DeepEPDispatcher(ep_layer.ep_config, ep_layer.num_experts, ep_layer.hidden_dim)
            layer.mlp = ep_layer.to(DEV)
    model.requires_grad_(False)
    for layer in model.model.layers:
        layer.self_attn.requires_grad_(True)
    install_recompute_scopes(model)
    return model


def _unread_step(model, unread: list) -> tuple:
    """``_step`` with each unread down projection's result filled with NaN and recorded, and the MoE calls counted."""
    calls = []

    def poisoned(mat_a, mat_b, *, offs=None, compute_output=True):
        out = grouped_mm(mat_a, mat_b, offs=offs, compute_output=compute_output)
        if not compute_output:
            unread.append(None)
            with torch.no_grad():
                out.fill_(float("nan"))
        return out

    hooks = [
        module.register_forward_hook(lambda *_: calls.append(None))
        for module in model.modules()
        if isinstance(module, EPInkling2LoopMoELayer)
    ]
    compute.grouped_mm = poisoned
    try:
        return (*_step(model), len(calls))
    finally:
        compute.grouped_mm = grouped_mm
        for hook in hooks:
            hook.remove()


def check_unread_expert_output_bit_for_bit() -> None:
    """``HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT``: Mini on Halo's EP layers with every layer checkpointed runs each
    recompute's down projection with no GEMM, its result NaN, and keeps its loss and every gradient bit for bit; with
    the convolutions after the MLP trained, which read that result, no down projection goes unread."""
    os.environ.update(dict.fromkeys(UNREAD_OUTPUT_KNOBS, "1"))
    try:
        model = _mini_on_ep_layers()
        for trained in (False, True):
            for layer in model.model.layers:
                layer.post_mlp_convolution.requires_grad_(trained)
            os.environ.pop(SKIP_UNREAD_KNOB, None)
            inkling2_compiled.patch_inkling2_compiled_forwards()
            held_loss, held_grads, _ = _unread_step(model, [])
            os.environ[SKIP_UNREAD_KNOB] = "1"
            inkling2_compiled.patch_inkling2_compiled_forwards()
            unread = []
            loss, grads, moe_calls = _unread_step(model, unread)
            differ = [name for name, grad in grads.items() if not torch.equal(grad, held_grads[name])]
            log(
                f"  convolutions trained {trained}: {len(unread)} of {moe_calls} MoE calls unread, {len(differ)} differ"
            )
            assert len(unread) == (0 if trained else moe_calls // 2) and moe_calls > 0, f"{len(unread)} unread"
            assert torch.equal(loss, held_loss), "the unread expert output changed the loss"
            assert grads.keys() == held_grads.keys() and not differ, f"gradients that changed: {differ}"
    finally:
        for knob in (*UNREAD_OUTPUT_KNOBS, SKIP_UNREAD_KNOB):
            os.environ.pop(knob, None)
        inkling2_compiled.patch_inkling2_compiled_forwards()


@gpu_test_main(exact_world_size=1, prefix="inkling2_compiled", partial_state=False)
def run(ctx) -> dict:
    configure_float32_matmul_precision()
    apply_inkling2_patches()
    models = {family: _tiny(family) for family in FAMILIES}
    eager = {family: _step(model) for family, model in models.items()}
    halo_convolutions = {
        "short": loop_modeling.Inkling2LoopShortConvolution.forward,
        "dynamic": loop_modeling.Inkling2LoopDynamicShortConvolution.forward,
    }
    os.environ[KNOB] = "1"
    inkling2_compiled.patch_inkling2_compiled_forwards()
    checks: dict[str, bool] = {}
    for kind in ("block", "message"):
        record_check(checks, f"{kind}_residual_exact", lambda kind=kind: check_residual_is_exact(kind))
    record_check(checks, "residual_layouts", check_residual_layouts)
    for kind, halo_forward in halo_convolutions.items():
        for layout in CONVOLUTION_LAYOUTS:
            record_check(
                checks,
                f"{kind}_{layout}_convolution",
                lambda kind=kind, layout=layout, halo_forward=halo_forward: check_convolution(
                    kind, layout, halo_forward
                ),
            )
    record_check(checks, "convolution_widths_static", check_convolution_widths_static)
    for family, model in models.items():
        record_check(
            checks, f"{family}_step", lambda model=model, family=family: check_step_matches_eager(model, eager[family])
        )
    record_check(checks, "fused_layers_bit_for_bit", check_fused_layers_bit_for_bit)
    record_check(checks, "residual_split_gradients_bit_for_bit", check_residual_split_gradients_bit_for_bit)
    record_check(checks, "split_gradient_steps_bit_for_bit", check_split_gradient_steps_bit_for_bit)
    record_check(checks, "rms_norm_cast_bit_for_bit", check_rms_norm_cast_bit_for_bit)
    record_check(checks, "fused_norms_bit_for_bit", check_fused_norms_bit_for_bit)
    record_check(checks, "softcapped_swiglu_bit_for_bit", check_softcapped_swiglu_bit_for_bit)
    record_check(checks, "swiglu_kernel_step_bit_for_bit", check_swiglu_kernel_step_bit_for_bit)
    record_check(checks, "message_recompute_bit_for_bit", check_message_recompute_bit_for_bit)
    record_check(checks, "unread_expert_output_bit_for_bit", check_unread_expert_output_bit_for_bit)
    return {"checks": checks}


if __name__ == "__main__":
    run()
