#!/usr/bin/env python
"""``HALO_INKLING2_COMPILE`` on one GPU. At Inkling-2-Mini's width (2304) over its four finished blocks at 8,192 tokens,
the block and message residuals' Triton kernel is the exact residual rounded once on at least 99.99% of outputs, input
and query gradients, where Halo's fp32 form is not, and repeats bit for bit, also with no finished block and on a
strided slice of the blocks; the compiled short convolutions at Mini's widths
match Halo's on a packed row and on eight unpacked ones, and Mini's two widths through the one compiled short convolution
keep a static graph each; a tiny Inkling 2 and Inkling-2-Mini step on a packed row matches the eager step to fp32
rounding and repeats bit for bit."""

import os
import time

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import attention_residual
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.models.families import inkling2_compiled
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KNOB = "HALO_INKLING2_COMPILE"
# Inkling-2-Mini: hidden 2304, 24 layers in blocks of six, 8 key-value heads of 128 on its full-attention layers.
HIDDEN, BLOCKS, TOKENS = 2304, 4, 8192
KV_HEADS, HEAD_DIM = 8, 128
EXACT_SHARE_MIN = 0.9999
# fp64 rounding of a zero gradient over 1,024 positions of unit-scale inputs.
FP64_ZERO = 1e-10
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


def _exact_share(got: torch.Tensor, exact: torch.Tensor) -> float:
    return (got == exact.to(got.dtype)).double().mean().item()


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
        residual = module
    else:
        module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).to(DEV)
        extra, halo_forward, read = (5,), _message_attention_residual_forward, lambda query: query[5]
        residual = module.read_messages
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
    compiled = [_residual_step(lambda *states: residual(*states, *extra), inputs, probe, query) for _ in range(3)]
    fp32 = _residual_step(lambda *states: halo_forward(module, *states, *extra), inputs, probe, query)
    output, grads, _ = compiled[-1]
    shares = [_exact_share(output, exact), *(_exact_share(g, e) for g, e in zip(grads, exact_grads, strict=True))]
    control = _exact_share(fp32[0], exact)
    log(
        f"  {kind} residual, {TOKENS:,} tokens fwd+bwd: kernel {compiled[-1][2]:.1f} ms, exact on "
        f"{', '.join(f'{share:.6%}' for share in shares)}; Halo fp32 {fp32[2]:.1f} ms, exact on {control:.2%}"
    )
    assert all(share >= EXACT_SHARE_MIN for share in shares), shares
    assert control < FP32_EXACT_SHARE_MAX, f"the control matched the exact value on {control:.2%}"
    torch.testing.assert_close(output, fp32[0], rtol=1e-5, atol=1e-5)
    for repeat in compiled[:-1]:
        assert torch.equal(repeat[0], output), "a repeat changed the residual"
        assert all(torch.equal(a, b) for a, b in zip(repeat[1], grads, strict=True)), "a repeat changed a gradient"


def check_residual_layouts() -> None:
    """The kernel over no finished block (a model's first block residual) and over a slice of every other finished
    block (strides the decoder's ``block_states[..., k:, :]`` slices also carry), with four queries. A softmax over one
    block is constant, so with no finished block the queries' gradient is zero but for fp64 rounding, in the kernel as
    in the fp64 reference."""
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
            assert gap <= FP64_ZERO, f"a softmax over one block gave the queries a gradient of {gap:.3e}"
            grads, exact_grads = grads[:2], exact_grads[:2]
        pairs = [(output, exact), *((g, e) for g, e in zip(grads, exact_grads, strict=True) if g.numel())]
        shares = [_exact_share(got, want) for got, want in pairs]
        log(f"  residual over {name}: exact on {', '.join(f'{share:.6%}' for share in shares)}")
        assert all(share >= EXACT_SHARE_MIN for share in shares), (name, shares)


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


def _step(model):
    """Loss and gradients of one packed row under reentrant checkpointing, which runs every compiled forward without
    and with grad."""
    vocab = model.config.vocab_size
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, vocab, (1, sum(STEP_DOCUMENTS)), device=DEV, generator=generator)
    position_ids = torch.cat([torch.arange(length, device=DEV) for length in STEP_DOCUMENTS])[None]
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=input_ids, position_ids=position_ids, labels=input_ids).loss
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
    return {"checks": checks}


if __name__ == "__main__":
    run()
