#!/usr/bin/env python
"""``sigmoid_topk_route`` at Inkling-2-Mini's router shape. It picks the experts and gate weights the fp32 route picks,
up to logits within rounding of each other, takes the input gradient the fp32 autograd takes through the same picks,
runs bit for bit twice and replays from a CUDA graph over other inputs. Inkling-2-Mini's EP layer under
``HALO_INKLING2_ROUTER_KERNEL`` routes as without it and refuses an armed routing replay."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.sigmoid_topk_routing import sigmoid_topk_route
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, EXPERTS, TOP_K, SCALE, EPS = 2304, 128, 8, 2.5, 1e-20
TOKENS = 4096
# Logits a bf16 tensor-core sum and an fp32 one can order differently: about 2**-16 of a unit logit apart.
TIE = 1e-4


def _inputs(generator: torch.Generator, tokens: int = TOKENS):
    hidden = torch.randn(tokens, HIDDEN, device=DEV, generator=generator).bfloat16()
    weight = (0.02 * torch.randn(EXPERTS, HIDDEN, device=DEV, generator=generator)).bfloat16()
    bias = 0.05 * torch.randn(EXPERTS, device=DEV, generator=generator)
    return hidden, weight, bias


def _fp32_route(hidden, weight, bias, indices=None):
    """The fp32 route of the EP layer, at ``indices`` when given; ``(indices, weights, selection scores)``."""
    scores = F.linear(hidden.float(), weight.float()).sigmoid()
    select = scores + bias
    if indices is None:
        indices = torch.topk(select, TOP_K, dim=-1)[1]
    picked = scores.gather(1, indices)
    return indices, picked / (picked.sum(-1, keepdim=True) + EPS) * SCALE, select.detach()


def check_route_matches_fp32() -> None:
    hidden, weight, bias = _inputs(torch.Generator(device=DEV).manual_seed(0))
    indices, weights = sigmoid_topk_route(hidden, weight, bias, TOP_K, SCALE, EPS)
    ref_indices, _, select = _fp32_route(hidden, weight, bias)
    same = (indices.sort(-1)[0] == ref_indices.sort(-1)[0]).all(-1)
    # A row whose 8th and 9th selection scores sit within rounding may pick either.
    ranked = select.sort(-1, descending=True)[0]
    close = (ranked[:, TOP_K - 1] - ranked[:, TOP_K]) < TIE
    assert bool((same | close).all()), f"{int((~same & ~close).sum())} rows picked other experts with no near tie"
    assert int(same.sum()) > 0.99 * TOKENS, f"only {int(same.sum())} of {TOKENS} rows picked the fp32 route's experts"
    _, ref_weights, _ = _fp32_route(hidden, weight, bias, indices)
    error = (weights - ref_weights)[same].abs().max().item()
    assert error < 1e-5, f"gate weights {error:.2e} from the fp32 route's at the same picks"
    assert bool((indices.sort(-1)[0].diff(dim=-1) > 0).all()) and bool((weights > 0).all())


def check_gradient_matches_fp32_autograd() -> None:
    hidden, weight, bias = _inputs(torch.Generator(device=DEV).manual_seed(1))
    grad = torch.randn(TOKENS, TOP_K, device=DEV, generator=torch.Generator(device=DEV).manual_seed(2))
    leaf = hidden.clone().requires_grad_(True)
    indices, weights = sigmoid_topk_route(leaf, weight, bias, TOP_K, SCALE, EPS)
    weights.backward(grad)
    reference = hidden.double().requires_grad_(True)
    scores = F.linear(reference, weight.double()).sigmoid().gather(1, indices)
    (scores / (scores.sum(-1, keepdim=True) + EPS) * SCALE).backward(grad.double())
    error = fro_rel_err(leaf.grad, reference.grad)
    assert leaf.grad.dtype == torch.bfloat16 and error < 4e-3, f"input gradient {error:.2e} from fp64 (bf16: ~2e-3)"
    fp32 = hidden.clone().requires_grad_(True)
    _fp32_route(fp32, weight, bias, indices)[1].backward(grad)
    error = fro_rel_err(leaf.grad, fp32.grad)
    assert error < 1e-3, f"input gradient {error:.2e} from the fp32 autograd's at the same picks"


def check_repeat_bitwise() -> None:
    hidden, weight, bias = _inputs(torch.Generator(device=DEV).manual_seed(3))
    grad = torch.randn(TOKENS, TOP_K, device=DEV)
    runs = []
    for _ in range(2):
        leaf = hidden.clone().requires_grad_(True)
        indices, weights = sigmoid_topk_route(leaf, weight, bias, TOP_K, SCALE, EPS)
        weights.backward(grad)
        runs.append((indices, weights.detach(), leaf.grad))
    assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True)), "two runs differ"


def check_cuda_graph_replay() -> None:
    hidden, weight, bias = _inputs(torch.Generator(device=DEV).manual_seed(4), tokens=1000)
    grad = torch.randn(1000, TOP_K, device=DEV)
    static = hidden.clone().requires_grad_(True)

    def step():
        static.grad = None
        indices, weights = sigmoid_topk_route(static, weight, bias, TOP_K, SCALE, EPS)
        weights.backward(grad)
        return indices, weights.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
        captured_grad = static.grad
    for seed in (5, 6):
        fresh, _, _ = _inputs(torch.Generator(device=DEV).manual_seed(seed), tokens=1000)
        with torch.no_grad():
            static.copy_(fresh)
        graph.replay()
        leaf = fresh.clone().requires_grad_(True)
        indices, weights = sigmoid_topk_route(leaf, weight, bias, TOP_K, SCALE, EPS)
        weights.backward(grad)
        assert torch.equal(captured[0], indices) and torch.equal(captured[1], weights.detach())
        assert torch.equal(captured_grad, leaf.grad), f"replay {seed} differs from eager"


def _mini_layer() -> EPInkling2LoopMoELayer:
    torch.manual_seed(0)
    config = {
        **TINY_INKLING2_LOOP_TEXT,
        "hidden_size": HIDDEN,
        "moe_intermediate_size": 256,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
    }
    block = Inkling2LoopSparseMoeBlock(Inkling2LoopTextConfig(**config))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.02)
    for buffer in block.buffers():
        buffer.copy_(0.05 * torch.randn_like(buffer))
    layer = stubbed_rank_ep_layer(EPInkling2LoopMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True)
    return layer.to(DEV).requires_grad_(False)


def check_layer_routes_as_its_own(monkeypatch) -> None:
    layer = _mini_layer()
    flat = torch.randn(TOKENS, HIDDEN, device=DEV).bfloat16()
    monkeypatch.delenv("HALO_INKLING2_ROUTER_KERNEL", raising=False)
    ref_indices, ref_weights = layer._route_hidden_states(flat)
    monkeypatch.setenv("HALO_INKLING2_ROUTER_KERNEL", "1")
    indices, weights = layer._route_hidden_states(flat)
    order, ref_order = indices.sort(-1), ref_indices.sort(-1)
    same = (order[0] == ref_order[0]).all(-1)
    assert int(same.sum()) > 0.99 * TOKENS, f"only {int(same.sum())} of {TOKENS} rows routed as the layer's own"
    error = (weights.gather(1, order[1]) - ref_weights.gather(1, ref_order[1]))[same].abs().max().item()
    assert error < 1e-5, f"gate weights {error:.2e} from the layer's own"


def check_routing_replay_refused(monkeypatch) -> None:
    layer = _mini_layer()
    monkeypatch.setenv("HALO_INKLING2_ROUTER_KERNEL", "1")
    layer._forced_topk_indices = torch.zeros(16, TOP_K, dtype=torch.long, device=DEV)
    with pytest.raises(ValueError, match="routing replay armed"):
        layer._route_hidden_states(torch.randn(16, HIDDEN, device=DEV).bfloat16())


@gpu_test_main(exact_world_size=1, prefix="sigmoid_topk_routing", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    monkeypatch = pytest.MonkeyPatch()
    try:
        record_check(checks, "route_matches_fp32", check_route_matches_fp32)
        record_check(checks, "gradient_matches_fp32_autograd", check_gradient_matches_fp32_autograd)
        record_check(checks, "repeat_bitwise", check_repeat_bitwise)
        record_check(checks, "cuda_graph_replay", check_cuda_graph_replay)
        record_check(checks, "layer_routes_as_its_own", lambda: check_layer_routes_as_its_own(monkeypatch))
        record_check(checks, "routing_replay_refused", lambda: check_routing_replay_refused(monkeypatch))
    finally:
        monkeypatch.undo()
    log(f"checks: {checks}")
    return {"checks": checks}


if __name__ == "__main__":
    run()
