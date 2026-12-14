#!/usr/bin/env python
"""Halo's Triton grouped GEMM under ``HALO_GROUPED_MM_TRITON`` at Inkling-2-Mini's expert shapes: bit for bit torch's
output on skewed routing in both weight layouts, the same forward and gradients through ``grouped_mm`` as with the flag
off, on a thread holding no CUDA context, only where torch would take its small tile, torch for every call the kernel
does not take, and no compile after the first call of each weight layout."""

import os
import threading
from unittest import mock

import torch
import torch.nn.functional as F
from cuda.bindings import driver as cuda_driver

import halo.kernels.grouped_mm as grouped_mm_module
from halo.hardware import is_hopper_gpu
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM, grouped_mm
from halo.kernels.grouped_mm_triton import (
    GROUPED_MM_TRITON_CHUNK_ROWS,
    _grouped_mm_kernel,
    grouped_mm_triton,
    uses_grouped_mm_triton,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
KNOB = "HALO_GROUPED_MM_TRITON"
# Inkling-2-Mini's experts: hidden width, intermediate width, expert count.
HIDDEN, INTERMEDIATE, EXPERTS = 2304, 1152, 128
TOP_K = 8


def _flag(on: bool):
    return mock.patch.dict(os.environ, {KNOB: "1" if on else "0"})


def _routed_counts(tokens: int, seed: int) -> list[int]:
    """Rows per expert spread as Mini's router spreads them on the kit row: the fullest expert about eight times the
    mean, about one in ten empty."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.randn(EXPERTS, generator=generator).mul(1.2).exp()
    weights[torch.rand(EXPERTS, generator=generator) < 0.1] = 0
    rows = torch.multinomial(weights, tokens * TOP_K, replacement=True, generator=generator)
    return rows.bincount(minlength=EXPERTS).tolist()


ROUTINGS = {
    "routed 1k tokens": _routed_counts(1024, 0),
    "routed 4k tokens": _routed_counts(4096, 1),
    "one expert holds every row": [0] * 50 + [777] + [0] * (EXPERTS - 51),
    "one row each, odd tail": [1] * (EXPERTS - 1) + [197],
}


def _offsets(counts: list[int]) -> torch.Tensor:
    return torch.cumsum(torch.tensor(counts, device=DEV), 0).to(torch.int32)


def _weights() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    gate_up = torch.randn(EXPERTS, HIDDEN, 2 * INTERMEDIATE, device=DEV, dtype=torch.bfloat16) * 0.02
    down = torch.randn(EXPERTS, INTERMEDIATE, HIDDEN, device=DEV, dtype=torch.bfloat16) * 0.02
    return gate_up, down


def _rows(count: int, width: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(count, width, device=DEV, dtype=torch.bfloat16)


def _expert_ffn(tokens: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    gate, up = grouped_mm(tokens, gate_up, offs=offs).chunk(2, dim=-1)
    return grouped_mm(F.silu(gate) * up, down, offs=offs)


def _compiled_binaries() -> int:
    return len(_grouped_mm_kernel.device_caches[torch.cuda.current_device()][0])


def test_the_kernel_matches_torch_bit_for_bit():
    """The four operand layouts of Mini's expert FFN: both forwards (contiguous ``[E, K, N]``) and both input gradients
    (the transposed view of a contiguous ``[E, N, K]``)."""
    gate_up, down = _weights()
    layouts = {
        "gate_up forward": (HIDDEN, gate_up),
        "down forward": (INTERMEDIATE, down),
        "gate_up input gradient": (2 * INTERMEDIATE, gate_up.transpose(-2, -1)),
        "down input gradient": (HIDDEN, down.transpose(-2, -1)),
    }
    with _flag(True):
        for routing, counts in ROUTINGS.items():
            offs = _offsets(counts)
            for layout, (width, weight) in layouts.items():
                rows = _rows(sum(counts), width, seed=len(layout))
                assert uses_grouped_mm_triton(rows, weight, offs), f"{routing}, {layout}: the kernel refused the call"
                ours = grouped_mm_triton(rows, weight, offs)
                torch_out = F.grouped_mm(rows, weight, offs=offs)
                diff = (ours.float() - torch_out.float()).abs().max().item()
                assert diff == 0.0, f"{routing}, {layout}: max difference {diff:.3e} from torch"
            log(f"  {routing}: four layouts bit for bit torch's PASS")


def test_a_thread_without_a_cuda_context_runs_the_kernel():
    """Autograd runs the input gradient on its own device thread, which holds no CUDA context until a runtime call
    binds one, and encoding a TMA descriptor needs one."""
    gate_up, _ = _weights()
    counts = ROUTINGS["routed 1k tokens"]
    rows, offs = _rows(sum(counts), HIDDEN, seed=4), _offsets(counts)
    outcome = {}

    def launch():
        outcome["context_before"] = int(cuda_driver.cuCtxGetCurrent()[1])
        try:
            outcome["out"] = grouped_mm_triton(rows, gate_up, offs)
            torch.cuda.synchronize()
        except Exception as error:  # noqa: BLE001 - reported on the main thread
            outcome["error"] = error

    thread = threading.Thread(target=launch)
    thread.start()
    thread.join()
    # Anti-vacuity: a thread that already held a context would pass without the binding.
    assert outcome["context_before"] == 0, "the fresh thread already held a CUDA context"
    assert "error" not in outcome, f"the kernel raised on a thread without a context: {outcome.get('error')}"
    diff = (outcome["out"].float() - F.grouped_mm(rows, gate_up, offs=offs).float()).abs().max().item()
    assert diff == 0.0, f"the kernel's output on the fresh thread differs from torch's by {diff:.3e}"
    log("  kernel on a thread without a CUDA context PASS")


def test_grouped_mm_gives_the_flag_off_forward_and_gradients():
    """Frozen experts, as the kit row trains, and a trainable ``down``, whose weight gradient stays on torch."""
    gate_up, down = _weights()
    counts = ROUTINGS["routed 1k tokens"]
    offs = _offsets(counts)
    seed_grad = _rows(sum(counts), HIDDEN, seed=3)
    for trains_down in (False, True):
        results = {}
        for on in (True, False):
            tokens = _rows(sum(counts), HIDDEN, seed=2).requires_grad_()
            down_leaf = down.clone().requires_grad_(trains_down)
            with _flag(on), mock.patch.object(grouped_mm_module, "grouped_mm_triton", wraps=grouped_mm_triton) as spy:
                out = _expert_ffn(tokens, gate_up, down_leaf, offs)
                out.backward(seed_grad)
            # Two forwards and two input gradients: a count of zero would make the comparison below vacuous.
            assert spy.call_count == (4 if on else 0), f"flag {on}: the kernel ran {spy.call_count} times"
            results[on] = (out.detach(), tokens.grad, down_leaf.grad)
        for name, ours, theirs in zip(("output", "input gradient", "down gradient"), *results.values(), strict=True):
            if theirs is None:
                assert ours is None, f"{name}: present with the flag on only"
                continue
            diff = (ours.float() - theirs.float()).abs().max().item()
            assert diff == 0.0, f"trains_down={trains_down}: {name} differs by {diff:.3e} with the flag on"
        log(f"  trains_down={trains_down}: forward and gradients identical with the flag on and off PASS")


def test_calls_the_kernel_does_not_take_stay_on_torch():
    torch.manual_seed(0)
    groups, k, n = 4, 64, 128
    counts = [9, 0, 30, 1]
    rows = torch.randn(sum(counts), k, device=DEV, dtype=torch.bfloat16)
    weight = torch.randn(groups, k, n, device=DEV, dtype=torch.bfloat16)
    offs = _offsets(counts)
    with _flag(True):
        # Anti-vacuity: every refusal below changes one property of a call the kernel takes.
        assert uses_grouped_mm_triton(rows, weight, offs), "the kernel refused the base call"
        past_grid = GROUPED_MM_TRITON_CHUNK_ROWS * (2**16 - groups)
        refused = {
            "an output width off the 128-column tile": (rows, weight[..., :96].contiguous(), offs),
            "fp16 operands": (rows.half(), weight.half(), offs),
            "int64 offsets": (rows, weight, offs.long()),
            "more row tiles than the grid holds": (
                torch.empty(past_grid, k, device=DEV, dtype=torch.bfloat16),
                weight,
                offs,
            ),
            "offsets off 16-byte alignment": (rows, weight, torch.cat([offs[:1], offs])[1:]),
            "rows without a unit column stride": (rows.t().contiguous().t(), weight, offs),
            "weights in neither layout": (rows, torch.randn(groups, k, 2 * n, device=DEV).bfloat16()[..., ::2], offs),
            "zero rows": (rows[:0], weight, torch.zeros_like(offs)),
        }
        for case, operands in refused.items():
            assert not uses_grouped_mm_triton(*operands), f"the kernel took {case}"
    with _flag(False):
        assert not uses_grouped_mm_triton(rows, weight, offs), "the kernel took a call with the flag off"
    log(f"  {len(refused) + 1} refusals PASS")


def test_grouped_mm_runs_the_kernel_only_where_torch_takes_its_small_tile():
    """Past a mean of ``GROUPED_MM_SMALL_TILE_DIM`` rows torch's large tile runs, which the EP warm-up's second row
    count loads; a kernel taking those calls would leave it cold."""
    torch.manual_seed(0)
    groups, k, n = 4, 64, 128
    weight = torch.randn(groups, k, n, device=DEV, dtype=torch.bfloat16)
    launches = {}
    for rows_per_group in (GROUPED_MM_SMALL_TILE_DIM, GROUPED_MM_SMALL_TILE_DIM + 1):
        counts = [rows_per_group] * groups
        rows = torch.randn(sum(counts), k, device=DEV, dtype=torch.bfloat16)
        with _flag(True), mock.patch.object(grouped_mm_module, "grouped_mm_triton", wraps=grouped_mm_triton) as spy:
            grouped_mm(rows, weight, offs=_offsets(counts))
        launches[rows_per_group] = spy.call_count
    assert launches == {GROUPED_MM_SMALL_TILE_DIM: 1, GROUPED_MM_SMALL_TILE_DIM + 1: 0}, launches
    log(f"  kernel launches by mean rows per group: {launches} PASS")


def test_new_row_counts_compile_nothing():
    """A first compile mid-run stalls every peer in the next collective; once each layout has run, a step's routing
    must select no new binary."""
    gate_up, down = _weights()
    _grouped_mm_kernel.device_caches.clear()
    with _flag(True):
        for step, counts in enumerate([[1] * EXPERTS, *ROUTINGS.values()]):
            offs = _offsets(counts)
            tokens = _rows(sum(counts), HIDDEN, seed=step).requires_grad_()
            _expert_ffn(tokens, gate_up, down, offs).sum().backward()
            if step == 0:
                first = _compiled_binaries()
                assert first == 4, f"the first step compiled {first} binaries, expected one per layout"
            compiled = _compiled_binaries()
            assert compiled == first, f"routing {step} ({sum(counts)} rows) compiled {compiled - first} more binaries"
    log(f"  {first} binaries after the first step, none after {len(ROUTINGS)} more routings PASS")


def test_the_kernel_refuses_every_gpu_but_hopper():
    gate_up, _ = _weights()
    counts = ROUTINGS["routed 1k tokens"]
    with _flag(True):
        assert not uses_grouped_mm_triton(_rows(sum(counts), HIDDEN, seed=0), gate_up, _offsets(counts))
    log(f"  refused on {torch.cuda.get_device_name()} PASS")


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_triton", partial_state=False)
def run(ctx) -> dict:
    log(f"Triton grouped-GEMM tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    if not is_hopper_gpu():
        record_check(checks, "refuses_every_gpu_but_hopper", test_the_kernel_refuses_every_gpu_but_hopper)
        return {"checks": checks}
    record_check(checks, "matches_torch_bit_for_bit", test_the_kernel_matches_torch_bit_for_bit)
    record_check(checks, "runs_on_a_thread_without_a_context", test_a_thread_without_a_cuda_context_runs_the_kernel)
    record_check(
        checks, "grouped_mm_gives_the_flag_off_results", test_grouped_mm_gives_the_flag_off_forward_and_gradients
    )
    record_check(checks, "calls_it_does_not_take_stay_on_torch", test_calls_the_kernel_does_not_take_stay_on_torch)
    record_check(
        checks,
        "runs_only_where_torch_takes_its_small_tile",
        test_grouped_mm_runs_the_kernel_only_where_torch_takes_its_small_tile,
    )
    record_check(checks, "new_row_counts_compile_nothing", test_new_row_counts_compile_nothing)
    return {"checks": checks}


if __name__ == "__main__":
    run()
