"""``HALO_INKLING2_COMPILE``: Inkling 2's fp32 glue as compiled kernels. The block and message residuals are the exact
residual rounded once to fp32, where Halo's fp32 form is not; the compiled short convolutions match Halo's on packed
and unpacked rows; on the tiny Inkling-2-Mini a compiled step matches the eager one to fp32 rounding and repeats bit
for bit, and its fused decoder layers (``HALO_INKLING2_FUSED_LAYERS``) match it bit for bit; the SwiGLU kernel knob
replaces the two SwiGLU forwards alone and leaves a CPU call on the compiled one; the knob off changes nothing, and a
run of several ranks and a fusion or kernel knob without the knob it builds on are refused. A fused layer tells its MLP
that the call's output goes unread only where the convolution after it reads no value of its input."""

from __future__ import annotations

import types

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families import inkling2_compiled
from halo.models.families.inkling2 import (
    UPSTREAM_DECODER_LAYER_FORWARDS,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_INKLING2_COMPILE"
FUSED_LAYERS_KNOB = "HALO_INKLING2_FUSED_LAYERS"
FUSED_NORMS_KNOB = "HALO_INKLING2_FUSED_NORMS"
SWIGLU_KERNEL_KNOB = "HALO_INKLING2_SWIGLU_KERNEL"
SWIGLU_ROUTING_KNOB = "HALO_INKLING2_SWIGLU_ROUTING_GRADIENT"
SKIP_UNREAD_KNOB = "HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT"
# Each class whose forward the knob replaces, in both modeling modules.
GLUE = (
    "UnweightedRMSNorm",
    "L2Clip",
    "ScaledL2Clip",
    "LogScale",
    "LogScaledL2Clip",
    "GatedOutputProjection",
    "Softcap",
    "SoftcappedSwiGLU",
    "BlockAttentionResidual",
    "ShortConvolution",
    "DynamicShortConvolution",
)
COMPILED_CLASSES = (
    *(getattr(inkling2_modeling, f"Inkling2{name}") for name in GLUE),
    *(getattr(loop_modeling, f"Inkling2Loop{name}") for name in GLUE),
    loop_modeling.Inkling2LoopMessageAttentionResidual,
    loop_modeling.Inkling2LoopMessageGate,
)
# The compiled residual is the fp64 value rounded once; the share of outputs that equals it.
EXACT_SHARE_MIN = 0.9999
# Halo's fp32 residual rounds at every operation, so far fewer of its outputs are the rounded exact value.
FP32_EXACT_SHARE_MAX = 0.9
# The packed documents: one shorter than the kernel, and one of a single token.
DOCUMENTS = (7, 2, 1, 14)
# A compiled step against the eager one: fp32 rounding, each gradient within this share of its largest element.
STEP_GRAD_TOLERANCE = 1e-4
STEP_LOSS_TOLERANCE = 1e-5


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


@pytest.fixture
def knob(monkeypatch):
    """The knob on and the fusion knobs off, every class forward, ``_compiled_forwards`` and dynamo setting the patch
    writes restored after."""
    monkeypatch.setenv(KNOB, "1")
    for name in (FUSED_LAYERS_KNOB, FUSED_NORMS_KNOB, SWIGLU_KERNEL_KNOB, SWIGLU_ROUTING_KNOB):
        monkeypatch.delenv(name, raising=False)
    for owner in (*COMPILED_CLASSES, *UPSTREAM_DECODER_LAYER_FORWARDS):
        monkeypatch.setattr(owner, "forward", owner.forward)
    monkeypatch.setattr(inkling2_compiled, "_compiled_forwards", {})
    for name in ("specialize_float", "recompile_limit"):
        monkeypatch.setattr(torch._dynamo.config, name, getattr(torch._dynamo.config, name))
    yield
    torch._dynamo.reset()


def _forwards() -> dict[type, object]:
    return {owner: owner.forward for owner in COMPILED_CLASSES}


def test_the_knob_off_changes_nothing(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    before = _forwards()
    inkling2_compiled.patch_inkling2_compiled_forwards()
    assert _forwards() == before


def test_a_run_of_several_ranks_is_refused(knob, monkeypatch):
    monkeypatch.setattr(inkling2_compiled, "get_global_world_size", lambda: 2)
    before = _forwards()
    with pytest.raises(ValueError, match="stalls the other 1 ranks.*Unset it"):
        inkling2_compiled.patch_inkling2_compiled_forwards()
    assert _forwards() == before


@pytest.mark.parametrize(
    ("knobs", "message"),
    [
        ({FUSED_LAYERS_KNOB: "1"}, "Set HALO_INKLING2_COMPILE=1"),
        ({KNOB: "1", FUSED_NORMS_KNOB: "1"}, "Set HALO_INKLING2_FUSED_LAYERS=1"),
        ({SWIGLU_KERNEL_KNOB: "1"}, "Set HALO_INKLING2_COMPILE=1"),
        ({KNOB: "1", SWIGLU_ROUTING_KNOB: "1"}, "Set HALO_INKLING2_SWIGLU_KERNEL=1"),
        ({KNOB: "1", FUSED_LAYERS_KNOB: "1", SKIP_UNREAD_KNOB: "1"}, "Set HALO_INKLING2_SWIGLU_ROUTING_GRADIENT=1"),
        (
            {KNOB: "1", SWIGLU_KERNEL_KNOB: "1", SWIGLU_ROUTING_KNOB: "1", SKIP_UNREAD_KNOB: "1"},
            "and HALO_INKLING2_FUSED_LAYERS=1",
        ),
    ],
)
def test_a_knob_without_the_knob_it_builds_on_is_refused(knob, monkeypatch, knobs, message):
    monkeypatch.delenv(KNOB)
    for name, value in knobs.items():
        monkeypatch.setenv(name, value)
    before = {owner: owner.forward for owner in (*COMPILED_CLASSES, *UPSTREAM_DECODER_LAYER_FORWARDS)}
    with pytest.raises(ValueError, match=message):
        inkling2_compiled.patch_inkling2_compiled_forwards()
    assert {owner: owner.forward for owner in before} == before


def test_the_knob_replaces_every_glue_forward_once(knob):
    before = _forwards()
    inkling2_compiled.patch_inkling2_compiled_forwards()
    after = _forwards()
    assert set(inkling2_compiled._compiled_forwards) == {(owner, None) for owner in COMPILED_CLASSES}
    assert all(after[owner] is not before[owner] for owner in COMPILED_CLASSES)
    inkling2_compiled.patch_inkling2_compiled_forwards()
    apply_inkling2_patches()
    assert _forwards() == after, "a second patch or Halo's own patches replaced a compiled forward"


def test_the_swiglu_kernel_knob_replaces_the_swiglu_forwards_alone(knob, monkeypatch):
    """The kernel's forward over the compiled one on both SwiGLU classes and nowhere else; a CPU call, which the kernel
    does not take, runs the compiled forward."""
    inkling2_compiled.patch_inkling2_compiled_forwards()
    compiled = _forwards()
    monkeypatch.setenv(SWIGLU_KERNEL_KNOB, "1")
    inkling2_compiled.patch_inkling2_compiled_forwards()
    after = _forwards()
    swiglus = {inkling2_modeling.Inkling2SoftcappedSwiGLU, loop_modeling.Inkling2LoopSoftcappedSwiGLU}
    assert {owner for owner in COMPILED_CLASSES if after[owner] is not compiled[owner]} == swiglus
    module = loop_modeling.Inkling2LoopSoftcappedSwiGLU(
        types.SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
    )
    gate, up = (torch.randn(6, 16, generator=torch.Generator().manual_seed(0)) * 4).chunk(2, dim=-1)
    expected = compiled[loop_modeling.Inkling2LoopSoftcappedSwiGLU](module, gate, up)
    assert torch.equal(module(gate, up), expected)


def _fp64_residual(block_states, partial, queries, eps):
    """The residual as matmuls, every step in fp64: ``[..., queries, hidden]``."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).double()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (stacked @ queries.double().T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _exact_share(got: torch.Tensor, exact: torch.Tensor) -> float:
    return (got == exact.to(got.dtype)).double().mean().item()


def _residual_case(kind: str, blocks: int):
    """The module, the extra forward arguments, Halo's fp32 forward, the inputs and the queries as one ``[q, hidden]``."""
    torch.manual_seed(blocks)
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    hidden = config.hidden_size
    inputs = (torch.randn(3, 96, blocks, hidden, requires_grad=True), torch.randn(3, 96, hidden, requires_grad=True))
    if kind == "block":
        module = loop_modeling.Inkling2LoopBlockAttentionResidual(config, num_queries=3)
        torch.nn.init.normal_(module.query)
        return module, (), _block_attention_residual_forward, inputs, module.query
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config)
    torch.nn.init.normal_(module.query)
    layer = 1
    return module, (layer,), _message_attention_residual_forward, inputs, module.query[layer]


def _stacked(output) -> torch.Tensor:
    return torch.stack(output, dim=-2) if isinstance(output, tuple) else output


@pytest.mark.parametrize("blocks", [0, 4])
@pytest.mark.parametrize("kind", ["block", "message"])
def test_the_residual_is_the_exact_value_rounded_once(knob, kind, blocks):
    """Outputs and input gradients of the compiled residual against the residual in fp64, rounded to fp32; Halo's fp32
    form, the negative control, misses that value on many outputs."""
    module, extra, halo_forward, inputs, queries = _residual_case(kind, blocks)
    exact_inputs = [state.detach().double().requires_grad_() for state in inputs]
    exact = _fp64_residual(*exact_inputs, queries.detach(), module.norm.eps)
    # fp32 values, so both backwards start from the same gradient.
    weights = torch.randn(exact.shape).double()
    exact_grads = torch.autograd.grad((exact * weights).sum(), exact_inputs)

    inkling2_compiled.patch_inkling2_compiled_forwards()
    output = _stacked(module(*inputs, *extra))
    assert output.dtype == torch.float32 and output.shape == exact.shape
    grads = torch.autograd.grad((output * weights.float()).sum(), inputs)
    assert _exact_share(output, exact) >= EXACT_SHARE_MIN
    for grad, exact_grad in zip(grads, exact_grads, strict=True):
        assert grad.numel() == 0 or _exact_share(grad, exact_grad) >= EXACT_SHARE_MIN

    with torch.no_grad():
        fp32 = _stacked(halo_forward(module, *inputs, *extra))
    torch.testing.assert_close(output, fp32, rtol=1e-5, atol=1e-5)
    if blocks:
        assert _exact_share(fp32, exact) < FP32_EXACT_SHARE_MAX, "the control matched the exact value"


def _packed_positions() -> torch.Tensor:
    return torch.cat([torch.arange(length) for length in DOCUMENTS])[None]


# Rows and their positions: the documents packed in one row, two rows each continuing its own document from its own
# position, and two rows sharing one row of positions.
LAYOUTS = {
    "packed": (1, _packed_positions),
    "rows": (2, lambda: torch.stack([torch.arange(sum(DOCUMENTS)), torch.arange(sum(DOCUMENTS)) + 5])),
    "shared": (2, lambda: torch.arange(sum(DOCUMENTS))[None]),
}


def _convolution(kind: str, rows: int = 1):
    torch.manual_seed(3)
    kernel = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT).conv_kernel_size
    if kind == "short":
        module = loop_modeling.Inkling2LoopShortConvolution(64, kernel, layer_idx=0, conv_idx=0)
        torch.nn.init.normal_(module.conv1d.weight)
        return module, None
    module = loop_modeling.Inkling2LoopDynamicShortConvolution(64, 32, 4, kernel, layer_idx=0, conv_idx=0)
    torch.nn.init.normal_(module.static_weight)
    torch.nn.init.normal_(module.weight_proj.weight, std=0.2)
    return module, torch.randn(rows, sum(DOCUMENTS), 32, requires_grad=True)


def _convolution_step(module, forward, hidden, dynamic_input, positions):
    module.document_positions = positions
    try:
        output = forward(module, hidden, dynamic_input)
    finally:
        module.document_positions = None
    inputs = [hidden, *(() if dynamic_input is None else (dynamic_input,)), *module.parameters()]
    weights = torch.linspace(-1.0, 1.0, output.numel()).view_as(output)
    return output, torch.autograd.grad((output * weights).sum(), inputs)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", ["short", "dynamic"])
def test_the_compiled_convolutions_match_halos(knob, kind, layout):
    """Rows through the compiled masked sums against Halo's convolution, outputs and gradients; on the packed row the
    same sums over one document's positions, the negative control, let the taps cross into the earlier documents."""
    owner = (
        loop_modeling.Inkling2LoopShortConvolution
        if kind == "short"
        else loop_modeling.Inkling2LoopDynamicShortConvolution
    )
    halo_forward = owner.forward
    inkling2_compiled.patch_inkling2_compiled_forwards()
    compiled_forward = owner.forward
    rows, build_positions = LAYOUTS[layout]
    module, dynamic_input = _convolution(kind, rows)
    hidden = torch.randn(rows, sum(DOCUMENTS), 64, requires_grad=True)
    positions = build_positions()

    expected, expected_grads = _convolution_step(module, halo_forward, hidden, dynamic_input, positions)
    output, grads = _convolution_step(module, compiled_forward, hidden, dynamic_input, positions)
    assert type(output.grad_fn).__name__ == "CompiledFunctionBackward", f"the {layout} rows took Halo's path"
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-5)
    if layout != "packed":
        return

    one_document = torch.arange(sum(DOCUMENTS))[None]
    if kind == "short":
        crossing = inkling2_compiled.masked_short_convolution(
            hidden, module.conv1d.weight.squeeze(1).T, module.conv1d.bias, one_document
        )
    else:
        crossing = inkling2_compiled.shifted_dynamic_convolution(
            hidden, module.weight_proj(dynamic_input), module.static_weight, one_document, module.num_heads
        )
    assert (crossing - expected).abs().max() > 1e-2, "the control's crossing taps changed nothing"


def test_a_padding_mask_takes_halos_convolution(knob):
    owner = loop_modeling.Inkling2LoopShortConvolution
    inkling2_compiled.patch_inkling2_compiled_forwards()
    module, _ = _convolution("short")
    hidden = torch.randn(1, sum(DOCUMENTS), 64, requires_grad=True)
    mask = torch.ones(1, sum(DOCUMENTS), dtype=torch.long)
    mask[0, :3] = 0
    module.document_positions = torch.arange(sum(DOCUMENTS))[None]
    try:
        output = owner.forward(module, hidden, conv_mask=mask)
    finally:
        module.document_positions = None
    assert type(output.grad_fn).__name__ != "CompiledFunctionBackward"


def _tiny_mini():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def _step(model, input_ids, position_ids):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=input_ids, position_ids=position_ids, labels=input_ids).loss
    loss.backward()
    return loss.detach(), {
        name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None
    }


def _reaches_compiled_code(grad_fn, depth: int = 3) -> bool:
    if grad_fn is None:
        return False
    if type(grad_fn).__name__ == "CompiledFunctionBackward":
        return True
    return depth > 0 and any(_reaches_compiled_code(nxt, depth - 1) for nxt, _ in grad_fn.next_functions)


# The glue a Mini decoder calls from eager code, each reached by the compiled step.
MINI_ENTRY_CLASSES = (
    "BlockAttentionResidual",
    "MessageAttentionResidual",
    "MessageGate",
    "ShortConvolution",
    "DynamicShortConvolution",
    "SoftcappedSwiGLU",
    "GatedOutputProjection",
)


@pytest.mark.parametrize("layout", ["packed", "rows"])
def test_a_compiled_mini_step_matches_eager_and_repeats_bit_for_bit(knob, layout):
    """Reentrant checkpointing runs each compiled forward without and with grad; packed and unpacked rows take the
    compiled convolutions."""
    model = _tiny_mini()
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    rows, build_positions = LAYOUTS[layout]
    input_ids = torch.randint(3, vocab, (rows, sum(DOCUMENTS)), generator=torch.Generator().manual_seed(1))
    position_ids = build_positions()
    eager_loss, eager_grads = _step(model, input_ids, position_ids)

    inkling2_compiled.patch_inkling2_compiled_forwards()
    reached = dict.fromkeys(MINI_ENTRY_CLASSES, False)
    entries = {getattr(loop_modeling, f"Inkling2Loop{name}"): name for name in MINI_ENTRY_CLASSES}

    def record(module, _, output):
        output = output[0] if isinstance(output, tuple) else output
        if torch.is_grad_enabled() and _reaches_compiled_code(output.grad_fn):
            reached[entries[type(module)]] = True

    handles = [module.register_forward_hook(record) for module in model.modules() if type(module) in entries]
    compiled_loss, compiled_grads = _step(model, input_ids, position_ids)
    for handle in handles:
        handle.remove()
    assert all(reached.values()), f"glue that ran eagerly: {[name for name, hit in reached.items() if not hit]}"

    torch.testing.assert_close(compiled_loss, eager_loss, rtol=STEP_LOSS_TOLERANCE, atol=0)
    assert compiled_grads.keys() == eager_grads.keys()
    for name, grad in compiled_grads.items():
        scale = eager_grads[name].abs().max().clamp_min(1e-12)
        assert (grad - eager_grads[name]).abs().max() <= STEP_GRAD_TOLERANCE * scale, name

    repeat_loss, repeat_grads = _step(model, input_ids, position_ids)
    assert torch.equal(repeat_loss, compiled_loss)
    assert all(torch.equal(repeat_grads[name], grad) for name, grad in compiled_grads.items())


def test_fused_decoder_layers_match_the_compiled_step_bit_for_bit(knob, monkeypatch):
    """Every decoder layer class of the tiny Mini, looped ones included, runs the fused glue under reentrant
    checkpointing, and the step's loss and every gradient equal the compiled step's."""
    model = _tiny_mini()
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    rows, build_positions = LAYOUTS["packed"]
    input_ids = torch.randint(3, vocab, (rows, sum(DOCUMENTS)), generator=torch.Generator().manual_seed(1))
    position_ids = build_positions()
    inkling2_compiled.patch_inkling2_compiled_forwards()
    compiled_loss, compiled_grads = _step(model, input_ids, position_ids)

    monkeypatch.setenv(FUSED_LAYERS_KNOB, "1")
    inkling2_compiled.patch_inkling2_compiled_forwards()
    layers = {type(module) for module in model.modules() if type(module) in UPSTREAM_DECODER_LAYER_FORWARDS}
    assert {loop_modeling.Inkling2LoopSlidingLoopDecoderLayer, loop_modeling.Inkling2LoopFullLoopDecoderLayer} < layers
    fused = dict.fromkeys(layers, False)
    tail = inkling2_compiled._FusedGlue.tail

    def recording_tail(glue, layer, *args, **kwargs):
        fused[type(layer)] = True
        return tail(glue, layer, *args, **kwargs)

    monkeypatch.setattr(inkling2_compiled._FusedGlue, "tail", recording_tail)
    fused_loss, fused_grads = _step(model, input_ids, position_ids)
    assert all(fused.values()), (
        f"layers that ran upstream's forward: {[c.__name__ for c, hit in fused.items() if not hit]}"
    )
    assert torch.equal(fused_loss, compiled_loss)
    assert fused_grads.keys() == compiled_grads.keys()
    assert all(torch.equal(fused_grads[name], grad) for name, grad in compiled_grads.items())


@pytest.mark.parametrize(
    ("positions", "trained", "reads_none"),
    [((1, 6), False, True), ((2, 6), False, True), ((1, 6), True, False), ((6,), False, False), (None, False, False)],
)
def test_a_convolution_reads_no_input_value_frozen_at_known_positions(positions, trained, reads_none):
    """The post-MLP convolution's backward holds only its taps and positions where they are frozen and the rows' ``[B,
    T]`` positions known; trained taps read the input, and so do rows Halo's eager convolution takes."""
    convolution = torch.nn.Conv1d(4, 4, 3, groups=4).requires_grad_(trained)
    convolution.document_positions = None if positions is None else torch.zeros(positions, dtype=torch.long)
    assert inkling2_compiled._reads_no_input_value(convolution) is reads_none


def test_the_mlp_learns_its_output_is_unread_for_the_call_alone():
    seen = []

    class EPLayer(torch.nn.Module):
        expert_output_unread = False

        def forward(self, hidden_states):
            seen.append(self.expert_output_unread)
            return hidden_states

    mlp = EPLayer()
    inkling2_compiled._call_with_output_unread(mlp, torch.ones(1))
    assert seen == [True] and not mlp.expert_output_unread
    with pytest.raises(ValueError, match=SKIP_UNREAD_KNOB):
        inkling2_compiled._call_with_output_unread(torch.nn.Identity(), torch.ones(1))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
