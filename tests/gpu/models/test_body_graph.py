#!/usr/bin/env python
"""``HALO_CUDA_GRAPH_BODY`` on one GPU, over a tiny Inkling 2 and Inkling-2-Mini with their compiled glue and every
decoder layer unchecked, training the attention projections as the Mini row's LoRA does: once captured, the replayed
body's last hidden state and the trained weights' gradients equal the eager body's bit for bit on fresh rows each step,
and so do gradients accumulated over three micro-batches; a call with a checkpointed layer, a padding mask or positions
of its own runs eagerly; a capture that runs out of memory leaves the body eager and the next eager step exact."""

import os

import torch

from halo.models import body_graph
from halo.models.families import inkling2_compiled
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing_plan import apply_checkpointing_policy
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
FAMILIES = ("inkling2_text", "inkling2_loop_text")
TOKENS = 96
STEPS = 4
MICRO_BATCHES = 3
TRAINED = (".self_attn.q_proj.", ".self_attn.k_proj.", ".self_attn.v_proj.", ".self_attn.o_proj.")


def _model(family: str):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    if family == "inkling2_loop_text":
        excite_messages(model)
    model = model.to(DEV, torch.bfloat16).train()
    for name, param in model.named_parameters():
        param.requires_grad_(any(part in name for part in TRAINED) and name.endswith("weight"))
    assert any(param.requires_grad for param in model.parameters()), "no attention projection to train"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    apply_checkpointing_policy(model, range(model.config.num_hidden_layers))
    return model


def _kwargs(ids: torch.Tensor) -> dict:
    return {"input_ids": ids, "position_ids": None, "attention_mask": torch.ones_like(ids), "use_cache": False}


def _rows(seed: int, count: int, vocab: int) -> list[torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    return [torch.randint(3, vocab, (1, TOKENS), device=DEV, generator=generator) for _ in range(count)]


def _accumulate(model, rows, *, graph: bool):
    """Last hidden states and the trained weights' gradients summed over ``rows``, one backward per row."""
    model.zero_grad(set_to_none=True)
    hidden_states = []
    for ids in rows:
        hidden = body_graph.run_body(model.model, **_kwargs(ids)) if graph else None
        if hidden is None:
            hidden = model.model(**_kwargs(ids)).last_hidden_state
        weights = torch.linspace(-1.0, 1.0, TOKENS, device=DEV)[None, :, None]
        (hidden.float().square() * weights).mean().backward()
        hidden_states.append(hidden.detach().clone())
        # The trainer frees a micro-batch's graph before the next forward, as a capture needs.
        del hidden
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return hidden_states, grads


def _assert_equal(got, expected, what: str) -> None:
    hidden_states, grads = got
    expected_hidden_states, expected_grads = expected
    assert all(torch.equal(a, b) for a, b in zip(hidden_states, expected_hidden_states, strict=True)), (
        f"{what}: a replayed hidden state differs from the eager one"
    )
    assert grads.keys() == expected_grads.keys(), f"{what}: {sorted(grads)} != {sorted(expected_grads)}"
    for name, grad in grads.items():
        gap = (grad - expected_grads[name]).abs().max().item()
        assert gap == 0, f"{what}: {name} gradient off by {gap:.3e}"


def check_replay_exact(model) -> None:
    graph = None
    vocab = model.config.vocab_size
    for step in range(STEPS):
        rows = _rows(step, 1, vocab)
        eager = _accumulate(model, rows, graph=False)
        got = _accumulate(model, rows, graph=True)
        graph = body_graph._graphs[model.model]
        log(f"  step {step}: captured {graph.graphed is not None}")
        _assert_equal(got, eager, f"step {step}")
    assert graph.graphed is not None, f"no capture after {STEPS} unchecked training calls"


def check_accumulation_exact(model) -> None:
    vocab = model.config.vocab_size
    for step in range(2):
        rows = _rows(100 + step, MICRO_BATCHES, vocab)
        _assert_equal(_accumulate(model, rows, graph=True), _accumulate(model, rows, graph=False), f"step {step}")


def check_eager_calls(model) -> None:
    body = model.model
    ids = _rows(7, 1, model.config.vocab_size)[0]
    base = _kwargs(ids)
    padded = base["attention_mask"].clone()
    padded[0, :5] = 0
    eager_calls = {
        "padding mask": {**base, "attention_mask": padded},
        "positions": {**base, "position_ids": torch.arange(TOKENS, device=DEV)[None]},
    }
    for what, kwargs in eager_calls.items():
        assert body_graph.run_body(body, **kwargs) is None, f"a call with {what} replayed the graph"
    layer = body_graph._graphs[body].layers[0]
    layer.gradient_checkpointing = True
    try:
        assert body_graph.run_body(body, **base) is None, "a call with a checkpointed layer replayed the graph"
    finally:
        layer.gradient_checkpointing = False
    assert body_graph.run_body(body, **base) is not None, "the graph stopped replaying after an eager call"


def check_capture_out_of_memory(family: str) -> None:
    model = _model(family)
    vocab = model.config.vocab_size
    warm = _rows(200, 1, vocab)
    expected = _accumulate(model, warm, graph=False)
    _assert_equal(_accumulate(model, warm, graph=True), expected, "the warm call")
    # The allocator capped at what it holds: the capture's private pool cannot take a block.
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(DEV).total_memory
    torch.cuda.set_per_process_memory_fraction(torch.cuda.memory_reserved() / total)
    try:
        assert body_graph.run_body(model.model, **_kwargs(warm[0])) is None, "the capture fitted under the cap"
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    graph = body_graph._graphs[model.model]
    assert graph.refused and graph.graphed is None, "an out-of-memory capture left the graph live"
    rows = _rows(201, 2, vocab)
    _assert_equal(_accumulate(model, rows, graph=True), _accumulate(model, rows, graph=False), "after the refusal")


@gpu_test_main(exact_world_size=1, prefix="body_graph", partial_state=False)
def run(ctx) -> dict:
    os.environ["HALO_CUDA_GRAPH_BODY"] = "1"
    os.environ["HALO_INKLING2_COMPILE"] = "1"
    apply_inkling2_patches()
    inkling2_compiled.patch_inkling2_compiled_forwards()
    checks: dict[str, bool] = {}
    for family in FAMILIES:
        model = _model(family)
        record_check(checks, f"{family}_replay_exact", lambda model=model: check_replay_exact(model))
        record_check(checks, f"{family}_accumulation_exact", lambda model=model: check_accumulation_exact(model))
        record_check(checks, f"{family}_eager_calls", lambda model=model: check_eager_calls(model))
    record_check(checks, "capture_out_of_memory", lambda: check_capture_out_of_memory(FAMILIES[0]))
    return {"checks": checks}


if __name__ == "__main__":
    run()
