#!/usr/bin/env python
"""memory.delta's delta rule on a GPU, flash-linear-attention's chunked kernel in bf16, matches the token loop in fp64
on the CPU: the reads, the recall reads, the final state and the gradients of q, k, v, beta and the starting state,
on rows whose padding writes nothing (beta 0) and from a non-zero state. A kernel that dropped the starting state, or
read with FLA's default 1/sqrt(key_dim) scale, misses far past the bar."""

import torch

from memory.delta import delta_rule
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

SEED = 1234
# Mini's memory: 8 heads, key and value 128; a batch of four episodes' notes, right-padded.
BATCH, TOKENS, HEADS, KEY_DIM, VALUE_DIM = 4, 300, 8, 128, 128
LENGTHS = (300, 271, 233, 190)
# bf16 inputs against an fp64 reference, as tests/gpu/kernels/test_fla_simple_gla.py bars FLA's ops.
TOL_MAXREL = 2e-2
TOL_GRAD_COS = 0.999
TOL_GRAD_FRO = 3e-2
INPUTS = ("q", "k", "v", "beta", "state", "recall_q")


def _unit(gen: torch.Generator) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(BATCH, TOKENS, HEADS, KEY_DIM, generator=gen), dim=-1)


def _inputs() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(SEED)
    writes = torch.arange(TOKENS)[None] < torch.tensor(LENGTHS)[:, None]
    return {
        "q": _unit(gen),
        "k": _unit(gen),
        "v": torch.randn(BATCH, TOKENS, HEADS, VALUE_DIM, generator=gen),
        "beta": torch.rand(BATCH, TOKENS, HEADS, generator=gen) * writes[..., None],
        "state": 0.1 * torch.randn(BATCH, HEADS, VALUE_DIM, KEY_DIM, generator=gen),
        "recall_q": _unit(gen),
        "do": torch.randn(BATCH, TOKENS, HEADS, VALUE_DIM, generator=gen),
        "dr": torch.randn(BATCH, TOKENS, HEADS, VALUE_DIM, generator=gen),
        "ds": torch.randn(BATCH, HEADS, VALUE_DIM, KEY_DIM, generator=gen),
    }


def _run(leaves: dict[str, torch.Tensor], device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    inputs = {name: leaves[name].to(device, dtype).requires_grad_() for name in INPUTS}
    reads, recalls, state = delta_rule(**inputs)
    upstream = {name: leaves[name].to(device, dtype) for name in ("do", "dr", "ds")}
    ((reads * upstream["do"]).sum() + (recalls * upstream["dr"]).sum() + (state * upstream["ds"]).sum()).backward()
    out = {"reads": reads, "recalls": recalls, "state": state} | {f"d{n}": inputs[n].grad for n in INPUTS}
    return {name: tensor.detach().double().cpu() for name, tensor in out.items()}


def _check_matches_loop(leaves) -> None:
    kernel = _run(leaves, "cuda", torch.float32)
    loop = _run(leaves, "cpu", torch.float64)
    for name in ("reads", "recalls", "state"):
        error = max_abs_rel_err(kernel[name], loop[name])
        log(f"  {name}: max-rel {error:.2e}")
        assert error < TOL_MAXREL, f"{name} max-rel {error:.2e} exceeds {TOL_MAXREL:.0e}"
    for name in (f"d{n}" for n in INPUTS):
        cos, fro = cos_sim(kernel[name], loop[name], label=name), fro_rel_err(kernel[name], loop[name])
        log(f"  {name}: cos {cos:.6f}, fro {fro:.2e}")
        assert cos > TOL_GRAD_COS, f"{name} cosine {cos:.6f} under {TOL_GRAD_COS}"
        assert fro < TOL_GRAD_FRO, f"{name} error {fro:.2e} exceeds {TOL_GRAD_FRO:.0e}"


def _check_padding_writes_nothing(leaves) -> None:
    """A row cut at its length ends in the state the padded row ends in, since beta is 0 on the padding."""
    padded = _run(leaves, "cuda", torch.float32)["state"]
    for row, length in enumerate(LENGTHS):
        cut = {name: leaves[name][row : row + 1, :length] for name in ("q", "k", "v", "beta", "recall_q")}
        cut |= {"state": leaves["state"][row : row + 1]}
        alone = delta_rule(**{name: tensor.cuda() for name, tensor in cut.items()})[2].double().cpu()
        error = max_abs_rel_err(padded[row : row + 1], alone)
        assert error < TOL_MAXREL, f"row {row}: padding moved the state by max-rel {error:.2e}"


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="memory_delta_kernel")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    leaves = _inputs()
    log("\n--- chunked kernel against the fp64 loop ---")
    record_check(checks, "kernel_matches_loop", lambda: _check_matches_loop(leaves))
    log("\n--- padding ---")
    record_check(checks, "padding_writes_nothing", lambda: _check_padding_writes_nothing(leaves))
    return {"checks": checks}


if __name__ == "__main__":
    run()
