"""``HALO_INKLING2_COMPILE``: Inkling 2's fp32 glue as compiled kernels. The block and message residuals are the exact
residual rounded once to fp32, where Halo's fp32 form is not; the compiled short convolutions match Halo's on packed
and unpacked rows; on the tiny Inkling-2-Mini a compiled step matches the eager one to fp32 rounding and repeats bit
for bit; the knob off changes nothing and a run of several ranks is refused."""

from __future__ import annotations

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families import inkling2_compiled
from halo.models.families.inkling2 import (
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    apply_inkling2_patches,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

KNOB = "HALO_INKLING2_COMPILE"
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
    """The knob on, every class forward, Mini's message read, ``_compiled_forwards`` and dynamo setting the patch writes
    restored after."""
    monkeypatch.setenv(KNOB, "1")
    for owner in COMPILED_CLASSES:
        monkeypatch.setattr(owner, "forward", owner.forward)
    message_residual = loop_modeling.Inkling2LoopMessageAttentionResidual
    monkeypatch.setattr(message_residual, "read_messages", message_residual.read_messages)
    monkeypatch.setattr(inkling2_compiled, "_compiled_forwards", {})
    for name in ("specialize_float", "recompile_limit"):
        monkeypatch.setattr(torch._dynamo.config, name, getattr(torch._dynamo.config, name))
    yield
    torch._dynamo.reset()


def _forwards() -> dict[type, object]:
    """Each class's compiled entry: its forward, or Mini's message read, which each looped layer calls."""
    message_residual = loop_modeling.Inkling2LoopMessageAttentionResidual
    return {owner: owner.read_messages if owner is message_residual else owner.forward for owner in COMPILED_CLASSES}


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


def test_the_knob_replaces_every_glue_forward_once(knob):
    before = _forwards()
    inkling2_compiled.patch_inkling2_compiled_forwards()
    after = _forwards()
    assert set(inkling2_compiled._compiled_forwards) == set(COMPILED_CLASSES)
    assert all(after[owner] is not before[owner] for owner in COMPILED_CLASSES)
    inkling2_compiled.patch_inkling2_compiled_forwards()
    apply_inkling2_patches()
    assert _forwards() == after, "a second patch or Halo's own patches replaced a compiled forward"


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
    residual = module.read_messages if kind == "message" else module
    output = _stacked(residual(*inputs, *extra))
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


# The glue a Mini decoder calls from eager code, each reached by the compiled step; the message read is a method each
# looped layer calls.
MINI_ENTRY_CLASSES = (
    "BlockAttentionResidual",
    "MessageGate",
    "ShortConvolution",
    "DynamicShortConvolution",
    "SoftcappedSwiGLU",
    "GatedOutputProjection",
)


@pytest.mark.parametrize("layout", ["packed", "rows"])
def test_a_compiled_mini_step_matches_eager_and_repeats_bit_for_bit(knob, monkeypatch, layout):
    """Reentrant checkpointing runs each compiled forward without and with grad; packed and unpacked rows take the
    compiled convolutions."""
    model = _tiny_mini()
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    rows, build_positions = LAYOUTS[layout]
    input_ids = torch.randint(3, vocab, (rows, sum(DOCUMENTS)), generator=torch.Generator().manual_seed(1))
    position_ids = build_positions()
    eager_loss, eager_grads = _step(model, input_ids, position_ids)

    inkling2_compiled.patch_inkling2_compiled_forwards()
    reached = dict.fromkeys((*MINI_ENTRY_CLASSES, "MessageRead"), False)
    entries = {getattr(loop_modeling, f"Inkling2Loop{name}"): name for name in MINI_ENTRY_CLASSES}

    def record(module, _, output):
        output = output[0] if isinstance(output, tuple) else output
        if torch.is_grad_enabled() and _reaches_compiled_code(output.grad_fn):
            reached[entries[type(module)]] = True

    handles = [module.register_forward_hook(record) for module in model.modules() if type(module) in entries]
    message_residual = loop_modeling.Inkling2LoopMessageAttentionResidual
    compiled_read = message_residual.read_messages

    def recorded_read(*args):
        messages = compiled_read(*args)
        if torch.is_grad_enabled() and _reaches_compiled_code(messages.grad_fn):
            reached["MessageRead"] = True
        return messages

    with monkeypatch.context() as recording:
        recording.setattr(message_residual, "read_messages", recorded_read)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
