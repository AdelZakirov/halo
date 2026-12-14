#!/usr/bin/env python
"""``HALO_INKLING2_SWIGLU_ROUTING_GRADIENT`` latches the SwiGLU kernel that returns the routing weights' gradient on
Inkling 2's EP layers alone, and a layer whose expert FFN the gradient ``<grad_h, h> / w`` misses (expert TP, low
precision, an overridden FFN) refuses it before any expert runs. A call whose output goes unread runs its down
projection with no GEMM in a recompute alone, and refuses to where that projection is no single bf16 GEMM."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.kernels.lowp.spec import LowpSpec
from halo.models.gradient_checkpointing import RecomputeScope
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT

KNOB = "HALO_INKLING2_SWIGLU_ROUTING_GRADIENT"
# (world size, ep_size): expert TP is the quotient.
LAYOUTS = {"ep1": (1, 1), "etp2": (2, 1)}


def _inkling_layer(layout: str) -> EPInkling2LoopMoELayer:
    torch.manual_seed(0)
    block = Inkling2LoopSparseMoeBlock(Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.02)
    return stubbed_rank_ep_layer(EPInkling2LoopMoELayer, block.to(torch.bfloat16), *LAYOUTS[layout], 0, grouped=True)


@pytest.mark.parametrize("on", [True, False])
def test_the_knob_latches_the_routing_gradient_combine_on_inkling_alone(monkeypatch, on):
    if on:
        monkeypatch.setenv(KNOB, "1")
    else:
        monkeypatch.delenv(KNOB, raising=False)
    assert (_inkling_layer("ep1")._routing_gradient_combine is not None) is on
    monkeypatch.setenv(KNOB, "1")
    assert gemm_layer("qwen3_5_moe", "ep1", "defaults")._routing_gradient_combine is None


@pytest.mark.parametrize("refused", ["etp2", "lowp", "ffn_override"])
def test_an_expert_ffn_the_gradient_misses_refuses_the_combine(monkeypatch, refused):
    monkeypatch.setenv(KNOB, "1")
    layer = _inkling_layer("etp2" if refused == "etp2" else "ep1")
    if refused == "etp2":
        # Fused storage, as frozen banks keep under expert TP, so expert TP alone is what refuses.
        monkeypatch.setattr(EPInkling2LoopMoELayer, "_stores_fused_glu", property(lambda self: True))
    if refused == "lowp":
        layer.set_lowp_compute(LowpSpec(precision="fp8"), weight_cacheable=True)
    if refused == "ffn_override":
        monkeypatch.setattr(
            EPInkling2LoopMoELayer,
            "_grouped_expert_ffn",
            lambda self, *args: EPExpertComputeMixin._grouped_expert_ffn(self, *args),
        )
    calls = []
    layer._routing_gradient_combine = lambda gate_up, *, routing_weights: calls.append(gate_up)
    tokens, experts, weights, counts = routed_receive(layer, 4)
    with pytest.raises(ValueError, match="HALO_INKLING2_SWIGLU_ROUTING_GRADIENT"):
        layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
    assert not calls, "the refused layer ran its combine"


def _routed_ffn(layer: EPInkling2LoopMoELayer, *, unread: bool, scope_pass: int):
    """``layer._routed_glu_ffn`` over eight rows at the scope pass given (0: outside a checkpoint), its expert
    projections and an unread down projection's GEMM recorded in place of running."""
    projections = []

    def project(self, x, attr, offs, dtype):
        projections.append(attr)
        return x.new_zeros(x.shape[0], getattr(self, attr).shape[-1])

    def unread_gemm(mat_a, mat_b, *, offs, compute_output):
        projections.append(("unread", compute_output))
        return mat_a.new_empty(mat_a.shape[0], mat_b.shape[-1])

    layer._routing_gradient_combine = lambda gate_up, *, routing_weights: gate_up.chunk(2, dim=-1)[0]
    layer.expert_output_unread = unread
    tokens = torch.zeros(8, layer.hidden_dim, dtype=torch.bfloat16)
    offs = torch.full((layer.experts_per_rank,), 8, dtype=torch.int32)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EPInkling2LoopMoELayer, "_expert_proj", project)
        patch.setattr(compute, "grouped_mm", unread_gemm)
        scope = RecomputeScope()
        for _ in range(scope_pass - 1):
            with scope:
                pass
        if scope_pass:
            with scope:
                out = layer._routed_glu_ffn(tokens, offs, torch.ones(8), torch.bfloat16)
        else:
            out = layer._routed_glu_ffn(tokens, offs, torch.ones(8), torch.bfloat16)
    assert tuple(out.shape) == (8, layer.hidden_dim)
    return projections


@pytest.mark.parametrize(("unread", "scope_pass"), [(True, 2), (True, 1), (True, 0), (False, 2)])
def test_a_recompute_with_the_output_unread_runs_no_down_projection_gemm(monkeypatch, unread, scope_pass):
    monkeypatch.setenv(KNOB, "1")
    projections = _routed_ffn(_inkling_layer("ep1"), unread=unread, scope_pass=scope_pass)
    skipped = unread and scope_pass == 2
    assert projections == (["gate_up_proj", ("unread", False)] if skipped else ["gate_up_proj", "down_proj"])


@pytest.mark.parametrize("projection", ["adapted", "frozen_bank"])
def test_a_down_projection_off_one_bf16_gemm_refuses_to_go_unread(monkeypatch, projection):
    monkeypatch.setenv(KNOB, "1")
    layer = _inkling_layer("ep1")
    if projection == "adapted":
        layer._expert_lora_attrs, layer._expert_adapters_enabled = frozenset({"down_proj"}), True
    else:
        weight = layer.down_proj.data
        del layer.down_proj
        layer.register_buffer("down_proj", weight)
    with pytest.raises(ValueError, match="HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT"):
        _routed_ffn(layer, unread=True, scope_pass=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
