#!/usr/bin/env python
"""``HALO_INKLING2_SWIGLU_ROUTING_GRADIENT`` on one GPU. Inkling-2-Mini's EP layer at its widths and softcaps, with the
SwiGLU kernel returning the routing weights' gradient, keeps the layer's output and token gradient bit for bit, holds
exactly one expert output fewer for the backward, and gets a routing-weight gradient no further from the fp64 one than
the held-output path's; with LoRA and its dropout on both expert projections, no further from the held path's than two
roundings. On a width the kernel's column tiles do not divide, the kernel's routing gradient is ``<grad, output> / w`` a
row, zero at a zero weight, and leaves the ``gate_up`` gradient bit for bit; a strided ``gate_up`` is refused."""

import os

import pytest
import torch
from torch import nn
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.softcapped_swiglu import softcapped_swiglu
from halo.models.families import inkling2_compiled
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

DEV = "cuda"
KNOBS = ("HALO_INKLING2_COMPILE", "HALO_INKLING2_SWIGLU_KERNEL", "HALO_INKLING2_SWIGLU_ROUTING_GRADIENT")
# Inkling-2-Mini's expert widths, top-k and SwiGLU softcaps over 16 experts.
MINI_BLOCK = {
    **TINY_INKLING2_LOOP_TEXT,
    "hidden_size": 2304,
    "moe_intermediate_size": 1152,
    "n_routed_experts": 16,
    "num_experts_per_tok": 8,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
}
TOKENS = 2048
# Both paths round the gradient to bf16 once; each also rounds one operand of its dot to bf16, the held output or
# the down projection's input gradient.
ROUTING_GRAD_ERROR_RATIO_MAX = 1.5
# Each path's routing gradient is about 2**-8 from the exact one, so the two are within 2**-7; a factor two of margin.
ROUTING_GRAD_PATHS_TOLERANCE = 2**-6
EXPERT_LORA = ExpertLoraSpec(r=16, alpha=32, dropout=0.1)
# Rows past a multiple of the kernel's 16-row tile and a width past a multiple of its 128-column tile.
KERNEL_ROWS, KERNEL_WIDTH = 1000, 200
# A bf16 result of an fp32 sum against the fp64 sum: one rounding, 2**-8 relative to its largest entry with margin.
KERNEL_GRAD_TOLERANCE = 2**-7


def _mini_layer(expert_lora: ExpertLoraSpec | None = None) -> EPInkling2LoopMoELayer:
    """Mini's EP layer at EP1 with frozen experts, as the kit row runs it; with ``expert_lora`` its adapters start from
    random ``B`` as well, so their delta is not zero."""
    torch.manual_seed(0)
    block = Inkling2LoopSparseMoeBlock(Inkling2LoopTextConfig(**MINI_BLOCK))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.02)
    layer = stubbed_rank_ep_layer(
        EPInkling2LoopMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True, expert_lora=expert_lora
    )
    for attr in layer._expert_lora_attrs:
        nn.init.normal_(getattr(layer, f"{attr}_lora_B"), std=0.02)
    return layer.to(DEV).requires_grad_(False)


def _routing(experts: int, top_k: int, generator: torch.Generator):
    """``(tokens, expert ids, weights)``: distinct experts a token, positive weights summing to the route scale."""
    tokens = torch.randn(TOKENS, MINI_BLOCK["hidden_size"], device=DEV, generator=generator).bfloat16()
    ids = torch.rand(TOKENS, experts, device=DEV, generator=generator).argsort(-1)[:, :top_k]
    scores = torch.randn(TOKENS, top_k, device=DEV, generator=generator).sigmoid()
    return tokens, ids, 2.5 * scores / scores.sum(-1, keepdim=True)


def _layer_step(layer, combine, tokens, ids, weights, grad):
    """``(output, token gradient, weight gradient, bytes the backward holds)`` with ``combine`` latched, each step
    drawing the same dropout masks."""
    layer._routing_gradient_combine = combine
    torch.manual_seed(3)
    tokens, weights = tokens.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    held: dict[int, int] = {}

    def pack(tensor):
        held[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = layer._compute_experts(tokens, ids, weights, torch.bfloat16, recv_counts=None)
    output.backward(grad)
    return output.detach(), tokens.grad, weights.grad, sum(held.values())


def _swiglu64(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    gate_cap, up_cap = MINI_BLOCK["mlp_gate_softcap"], MINI_BLOCK["mlp_up_softcap"]
    return torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * torch.tanh(up / up_cap) * up_cap


def _fp64_weight_gradient(layer, tokens, ids, weights, grad) -> torch.Tensor:
    """The routing weights' gradient of the layer's experts over its bf16 weights in fp64."""
    weights = weights.double().requires_grad_(True)
    output = torch.zeros(tokens.shape, dtype=torch.float64, device=DEV)
    for expert in range(layer.experts_per_rank):
        token, slot = torch.where(ids == expert)
        gate_up = tokens[token].double() @ layer.gate_up_proj[expert].double()
        expert_out = _swiglu64(gate_up) @ layer.down_proj[expert].double()
        output = output.index_add(0, token, weights[token, slot, None] * expert_out)
    output.backward(grad.double())
    return weights.grad


def _routed_and_held_steps(layer):
    """Both paths' steps on one routing, after checking what they must share; returns their weight gradients and the
    routing, gradient and inputs they ran on."""
    combine = layer._routing_gradient_combine
    assert combine is not None, "the switch latched no routing-gradient combine on Mini's EP layer"
    generator = torch.Generator(device=DEV).manual_seed(1)
    tokens, ids, weights = _routing(layer.experts_per_rank, MINI_BLOCK["num_experts_per_tok"], generator)
    grad = torch.randn(tokens.shape, device=DEV, generator=generator).bfloat16()
    held_out, held_tokens, held_weights, held_bytes = _layer_step(layer, None, tokens, ids, weights, grad)
    out, token_grad, weight_grad, routed_bytes = _layer_step(layer, combine, tokens, ids, weights, grad)
    assert torch.equal(out, held_out), "the routing-gradient combine changed the layer's output"
    assert torch.equal(token_grad, held_tokens), "the routing-gradient combine changed the token gradient"
    expert_output_bytes = ids.numel() * MINI_BLOCK["hidden_size"] * torch.bfloat16.itemsize
    assert held_bytes - routed_bytes == expert_output_bytes, (
        f"the backward holds {held_bytes - routed_bytes} bytes fewer, not the expert output's {expert_output_bytes}"
    )
    return weight_grad, held_weights, (tokens, ids, weights, grad)


def check_layer_routing_gradient() -> None:
    layer = _mini_layer()
    weight_grad, held_weights, (tokens, ids, weights, grad) = _routed_and_held_steps(layer)
    exact = _fp64_weight_gradient(layer, tokens, ids, weights, grad)
    routed_error, held_error = fro_rel_err(weight_grad, exact), fro_rel_err(held_weights, exact)
    log(f"routing-weight gradient against fp64: routed {routed_error:.3e}, held output {held_error:.3e}")
    assert routed_error <= ROUTING_GRAD_ERROR_RATIO_MAX * held_error, (
        f"routed error {routed_error:.3e} over {ROUTING_GRAD_ERROR_RATIO_MAX} x the held-output path's {held_error:.3e}"
    )


def check_layer_routing_gradient_expert_lora() -> None:
    layer = _mini_layer(EXPERT_LORA)
    assert layer._expert_lora_attrs == {"gate_up_proj", "down_proj"}, f"adapted {sorted(layer._expert_lora_attrs)}"
    weight_grad, held_weights, _ = _routed_and_held_steps(layer)
    error = fro_rel_err(weight_grad, held_weights)
    log(f"routing-weight gradient under expert LoRA and dropout against the held path: {error:.3e}")
    assert error <= ROUTING_GRAD_PATHS_TOLERANCE, f"routed off the held path by {error:.3e} under expert LoRA"


def check_kernel_routing_gradient() -> None:
    generator = torch.Generator(device=DEV).manual_seed(2)
    gate_up = torch.randn(KERNEL_ROWS, 2 * KERNEL_WIDTH, device=DEV, generator=generator).bfloat16()
    weights = torch.rand(KERNEL_ROWS, device=DEV, generator=generator).add(0.05).bfloat16()
    weights[::97] = 0.0
    grad = torch.randn(KERNEL_ROWS, KERNEL_WIDTH, device=DEV, generator=generator).bfloat16()
    caps = MINI_BLOCK["mlp_gate_softcap"], MINI_BLOCK["mlp_up_softcap"]
    plain = gate_up.clone().requires_grad_(True)
    output = softcapped_swiglu(plain, *caps)
    output.backward(grad)
    routed, routed_weights = gate_up.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    routed_output = softcapped_swiglu(routed, *caps, routing_weights=routed_weights)
    routed_output.backward(grad)
    assert torch.equal(routed_output, output), "the routing weights changed the kernel's output"
    assert torch.equal(routed.grad, plain.grad), "the routing weights changed the gate_up gradient"
    zero = weights == 0
    exact = torch.where(zero, 0.0, (grad.double() * output.detach().double()).sum(-1) / weights.double())
    assert torch.equal(routed_weights.grad[zero], torch.zeros_like(routed_weights.grad[zero])), (
        "a zero routing weight got a nonzero gradient"
    )
    error = max_abs_rel_err(routed_weights.grad, exact)
    assert error <= KERNEL_GRAD_TOLERANCE, f"routing-weight gradient off by {error:.3e} of its largest entry"
    strided = gate_up.t().contiguous().t()
    with pytest.raises(ValueError, match="contiguous CUDA tensor"):
        softcapped_swiglu(strided, *caps, routing_weights=weights)


@gpu_test_main(exact_world_size=1, prefix="swiglu_routing_gradient", partial_state=False)
def run(ctx) -> dict:
    for knob in KNOBS:
        os.environ[knob] = "1"
    inkling2_compiled.patch_inkling2_compiled_forwards()
    checks: dict[str, bool] = {}
    record_check(checks, "kernel_routing_gradient", check_kernel_routing_gradient)
    record_check(checks, "layer_routing_gradient", check_layer_routing_gradient)
    record_check(checks, "layer_routing_gradient_expert_lora", check_layer_routing_gradient_expert_lora)
    return {"checks": checks}


if __name__ == "__main__":
    run()
