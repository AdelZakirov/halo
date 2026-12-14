#!/usr/bin/env python
"""``HALO_FROZEN_EXPERTS_FP8`` on one SM100 GPU. The device layout puts each sorted slot on the row DeepGEMM's padded
layout gives it, empty experts and one expert taking every route included. Inkling-2-Mini's EP layer on the FP8 FFN
stays within an FP8 band of the fp64 output and gradients (above a floor, so a bf16 path fails), runs bit for bit
twice, replays from a CUDA graph over another routing, gives the same gradients when a recompute skips the down
projection, frees its bf16 experts while its state dict keeps them exact, and refuses experts that train. Under
``HALO_FROZEN_EXPERTS_FP8_PACKED_OPERANDS`` the tokens cast once each and the scales come packed, and the layer keeps
every bit."""

import os
from unittest import mock

import pytest
import torch
from torch import nn
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.lowp import frozen_expert_fp8
from halo.kernels.lowp.deepgemm import require_deepgemm
from halo.kernels.lowp.deepgemm_cast_triton import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    TILE,
    cast_rows_to_fp8,
    cast_token_rows_to_fp8,
)
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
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
# e4m3 keeps 3 mantissa bits, so each cast operand is off by about 2**-5 RMS; a product of three is near 5%. The floor
# fails a path that silently stays in bf16 (about 2**-8).
FP8_BAND = (0.01, 0.10)


def _mini_layer() -> EPInkling2LoopMoELayer:
    torch.manual_seed(0)
    block = Inkling2LoopSparseMoeBlock(Inkling2LoopTextConfig(**MINI_BLOCK))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.02)
    layer = stubbed_rank_ep_layer(EPInkling2LoopMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True)
    return layer.to(DEV).requires_grad_(False)


def _routing(experts: int, generator: torch.Generator, *, one_expert: bool = False, empty: int = 0):
    """``(tokens, expert ids, weights)``: distinct experts a token unless ``one_expert`` routes every slot to expert
    0, the last ``empty`` experts taking no route."""
    top_k = MINI_BLOCK["num_experts_per_tok"]
    tokens = torch.randn(TOKENS, MINI_BLOCK["hidden_size"], device=DEV, generator=generator).bfloat16()
    if one_expert:
        ids = torch.zeros(TOKENS, top_k, dtype=torch.long, device=DEV)
    else:
        ids = torch.rand(TOKENS, experts - empty, device=DEV, generator=generator).argsort(-1)[:, :top_k]
    scores = torch.randn(TOKENS, top_k, device=DEV, generator=generator).sigmoid()
    return tokens, ids, 2.5 * scores / scores.sum(-1, keepdim=True)


def _step(layer, tokens, ids, weights, grad):
    tokens, weights = tokens.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    output = layer._compute_experts(tokens, ids, weights, torch.bfloat16, recv_counts=None)
    output.backward(grad)
    return output.detach(), tokens.grad, weights.grad


def _fp64_step(gate_up_proj, down_proj, tokens, ids, weights, grad):
    """The layer's output and gradients over its bf16 experts in fp64."""
    gate_cap, up_cap = MINI_BLOCK["mlp_gate_softcap"], MINI_BLOCK["mlp_up_softcap"]
    tokens, weights = tokens.double().requires_grad_(True), weights.double().requires_grad_(True)
    output = torch.zeros(tokens.shape, dtype=torch.float64, device=DEV)
    for expert in range(gate_up_proj.shape[0]):
        token, slot = torch.where(ids == expert)
        gate, up = (tokens[token] @ gate_up_proj[expert].double()).chunk(2, dim=-1)
        hidden = torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * torch.tanh(up / up_cap) * up_cap
        output = output.index_add(0, token, weights[token, slot, None] * (hidden @ down_proj[expert].double()))
    output.backward(grad.double())
    return output.detach(), tokens.grad, weights.grad


def check_layout() -> None:
    generator = torch.Generator(device=DEV).manual_seed(4)
    experts, top_k = 16, 8
    for name, ids in (
        ("spread", torch.rand(TOKENS, experts, device=DEV, generator=generator).argsort(-1)[:, :top_k]),
        ("three empty", torch.rand(TOKENS, experts - 3, device=DEV, generator=generator).argsort(-1)[:, :top_k]),
        ("one expert", torch.full((TOKENS, top_k), 5, device=DEV)),
        ("one token", torch.arange(top_k, device=DEV)[None, :]),
    ):
        weights = torch.rand(ids.shape, device=DEV, generator=generator)
        token_idx, sorted_weights, expert_ids, offs, inv_map = sort_routing_by_expert(ids, weights, experts, None)
        layout = frozen_expert_fp8._expert_rows(token_idx, expert_ids, sorted_weights.bfloat16(), offs, inv_map)
        counts = torch.diff(offs.long(), prepend=offs.long().new_zeros(1)).cpu()
        starts = torch.cumsum((counts + TILE - 1) // TILE * TILE, 0) - (counts + TILE - 1) // TILE * TILE
        assert torch.equal(layout.ends.cpu().long(), starts + counts), f"{name}: group ends"
        expected_rows = torch.cat(
            [torch.arange(start, start + count) for start, count in zip(starts, counts, strict=True)]
        )
        assert torch.equal(layout.rows.cpu(), expected_rows), f"{name}: rows of the sorted slots"
        assert layout.capacity >= int(starts[-1] + counts[-1]), f"{name}: capacity under the last row"
        src = torch.full((layout.capacity,), -1, dtype=torch.int32)
        src[expected_rows] = token_idx.cpu().int()
        assert torch.equal(layout.src.cpu(), src), f"{name}: token of each row"
        live = layout.rows
        assert torch.equal(layout.weights[live], sorted_weights.bfloat16().float()), f"{name}: row weights"
        own = layout.src[layout.token_rows.reshape(-1)].view(ids.shape).long()
        assert torch.equal(own, torch.arange(ids.shape[0], device=DEV)[:, None].expand_as(ids)), (
            f"{name}: a token's rows hold another token"
        )
        assert torch.equal(layout.token_rows.cpu().flatten().sort()[0], expected_rows.sort()[0]), (
            f"{name}: token rows are not the slots' rows"
        )


def check_layer_against_fp64() -> None:
    layer = _mini_layer()
    gate_up_proj, down_proj = layer.gate_up_proj.detach().clone(), layer.down_proj.detach().clone()
    layer.apply_frozen_fp8_experts()
    generator = torch.Generator(device=DEV).manual_seed(1)
    for name, routing in (
        ("spread", _routing(16, generator)),
        ("two empty experts", _routing(16, generator, empty=2)),
        ("one expert", _routing(16, generator, one_expert=True)),
    ):
        tokens, ids, weights = routing
        grad = torch.randn(tokens.shape, device=DEV, generator=generator).bfloat16()
        got = _step(layer, tokens, ids, weights, grad)
        exact = _fp64_step(gate_up_proj, down_proj, tokens, ids, weights, grad)
        errors = [fro_rel_err(a, b) for a, b in zip(got, exact, strict=True)]
        log(f"{name}: output {errors[0]:.3e}, token gradient {errors[1]:.3e}, weight gradient {errors[2]:.3e}")
        for what, error in zip(("output", "token gradient", "weight gradient"), errors, strict=True):
            assert FP8_BAND[0] <= error <= FP8_BAND[1], f"{name}: {what} off fp64 by {error:.3e}, out of {FP8_BAND}"
        again = _step(layer, tokens, ids, weights, grad)
        assert all(torch.equal(a, b) for a, b in zip(got, again, strict=True)), f"{name}: a second run differs"


def check_bf16_experts_freed_and_state_dict_exact() -> None:
    layer = _mini_layer()
    gate_up_proj, down_proj = layer.gate_up_proj.detach().cpu(), layer.down_proj.detach().cpu()
    layer.apply_frozen_fp8_experts()
    assert layer.gate_up_proj.untyped_storage().nbytes() == 0, "the bf16 gate_up_proj still holds GPU memory"
    assert layer.down_proj.untyped_storage().nbytes() == 0, "the bf16 down_proj still holds GPU memory"
    state = layer.state_dict()
    assert torch.equal(state["gate_up_proj"], gate_up_proj), "the state dict's gate_up_proj is not the bf16 expert"
    assert torch.equal(state["down_proj"], down_proj), "the state dict's down_proj is not the bf16 expert"


def check_skipped_down_projection_keeps_gradients() -> None:
    layer = _mini_layer()
    layer.apply_frozen_fp8_experts()
    generator = torch.Generator(device=DEV).manual_seed(2)
    tokens, ids, weights = _routing(16, generator)
    grad = torch.randn(tokens.shape, device=DEV, generator=generator).bfloat16()
    token_idx, sorted_weights, expert_ids, offs, inv_map = sort_routing_by_expert(ids, weights, 16, None)
    results = []
    for compute_output in (True, False):
        x, w = tokens.clone().requires_grad_(True), sorted_weights.bfloat16().requires_grad_(True)
        out = frozen_expert_fp8.frozen_fp8_expert_ffn(
            x, token_idx, expert_ids, w, offs, inv_map, layer._frozen_fp8_experts, compute_output=compute_output
        )
        results.append(torch.autograd.grad(out, (x, w), grad))
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True)), "skipping the down projection moved a grad"


def check_cuda_graph_replay() -> None:
    layer = _mini_layer()
    layer.apply_frozen_fp8_experts()
    generator = torch.Generator(device=DEV).manual_seed(3)
    tokens, ids, weights = (t.clone() for t in _routing(16, generator))
    grad = torch.randn(tokens.shape, device=DEV, generator=generator).bfloat16()
    static_tokens, static_weights = tokens.clone().requires_grad_(True), weights.clone().requires_grad_(True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            out = layer._compute_experts(static_tokens, ids, static_weights, torch.bfloat16, recv_counts=None)
            torch.autograd.grad(out, (static_tokens, static_weights), grad)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer._compute_experts(static_tokens, ids, static_weights, torch.bfloat16, recv_counts=None)
        token_grad, weight_grad = torch.autograd.grad(out, (static_tokens, static_weights), grad)
    for routing in (_routing(16, generator, empty=3), _routing(16, generator, one_expert=True)):
        new_tokens, new_ids, new_weights = routing
        with torch.no_grad():
            static_tokens.copy_(new_tokens)
            static_weights.copy_(new_weights)
            ids.copy_(new_ids)
        graph.replay()
        eager = _step(layer, new_tokens, new_ids, new_weights, grad)
        replayed = (out, token_grad, weight_grad)
        assert all(torch.equal(a, b) for a, b in zip(replayed, eager, strict=True)), "the replay differs from eager"


def check_packed_operands_keep_every_bit() -> None:
    generator = torch.Generator(device=DEV).manual_seed(6)
    deep_gemm = require_deepgemm()
    for name, routing in (
        ("spread", _routing(16, generator)),
        ("three empty experts", _routing(16, generator, empty=3)),
        ("one expert", _routing(16, generator, one_expert=True)),
    ):
        tokens, ids, weights = routing
        token_idx, sorted_weights, expert_ids, offs, inv_map = sort_routing_by_expert(ids, weights, 16, None)
        layout = frozen_expert_fp8._expert_rows(token_idx, expert_ids, sorted_weights.bfloat16(), offs, inv_map)
        live = layout.rows
        hidden = MINI_BLOCK["hidden_size"]
        for floor in (REFERENCE_AMAX_FLOOR, GRADIENT_AMAX_FLOOR):
            data, sf = cast_rows_to_fp8(tokens, layout.src, hidden, floor)
            packed_data, packed_sf = cast_token_rows_to_fp8(tokens, layout.token_rows, layout.capacity, floor)
            want_sf = deep_gemm.transform_sf_into_required_layout(
                sf, layout.capacity, hidden, (1, 1, TILE), None, True
            )
            assert torch.equal(packed_data[live].view(torch.uint8), data[live].view(torch.uint8)), f"{name}: e4m3 rows"
            assert packed_sf.shape == want_sf.shape and packed_sf.stride() == want_sf.stride(), f"{name}: sf layout"
            assert torch.equal(packed_sf[live], want_sf[live]), f"{name}: packed scales"
        layer = _mini_layer()
        layer.apply_frozen_fp8_experts()
        grad = torch.randn(tokens.shape, device=DEV, generator=generator).bfloat16()
        plain = _step(layer, tokens, ids, weights, grad)
        with mock.patch.dict(os.environ, {"HALO_FROZEN_EXPERTS_FP8_PACKED_OPERANDS": "1"}):
            packed = _step(layer, tokens, ids, weights, grad)
        for what, a, b in zip(("output", "token gradient", "weight gradient"), plain, packed, strict=True):
            assert torch.equal(a, b), f"{name}: the packed operands moved the {what}"
    log("  packed operands: same e4m3 rows and scales, same output and gradients PASS")


def check_trained_experts_refused() -> None:
    layer = _mini_layer()
    layer.apply_frozen_fp8_experts()
    layer.gate_up_proj.requires_grad_(True)
    tokens, ids, weights = _routing(16, torch.Generator(device=DEV).manual_seed(5))
    with pytest.raises(ValueError, match="trains"):
        layer(tokens[None])


def check_refused_with_a_lowp_spec() -> None:
    layer = _mini_layer()
    layer._lowp = object()
    with pytest.raises(ValueError, match="lowp_precision"):
        layer.apply_frozen_fp8_experts()


@gpu_test_main(exact_world_size=1, prefix="frozen_expert_fp8", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    if torch.cuda.get_device_capability()[0] != 10:
        log("SKIP: the frozen FP8 experts run on SM100")
        return {"checks": checks}
    record_check(checks, "layout", check_layout)
    record_check(checks, "layer_against_fp64", check_layer_against_fp64)
    record_check(checks, "bf16_experts_freed_state_dict_exact", check_bf16_experts_freed_and_state_dict_exact)
    record_check(checks, "skipped_down_projection_keeps_gradients", check_skipped_down_projection_keeps_gradients)
    record_check(checks, "cuda_graph_replay", check_cuda_graph_replay)
    record_check(checks, "packed_operands_keep_every_bit", check_packed_operands_keep_every_bit)
    record_check(checks, "trained_experts_refused", check_trained_experts_refused)
    record_check(checks, "refused_with_a_lowp_spec", check_refused_with_a_lowp_spec)
    return {"checks": checks}


if __name__ == "__main__":
    run()
