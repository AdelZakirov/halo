#!/usr/bin/env python
"""The fused Gumbel-max draw on the GPU picks the token the torch noise picks, over gpt-oss's full vocabulary, for
1,024 rows at 20 positions, logits shaped like a model's (one strong token a row) and flat ones."""

import torch

from looped import generate
from looped.gumbel_triton import gumbel_argmax
from tests.common.harness import gpu_test_main

VOCAB = 201088


def _reference(logits, keys, positions):
    return (logits + generate.gumbel_noise(keys, positions, logits.shape[-1])).argmax(-1)


@torch.no_grad()
def run(ctx) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows = 1024
    keys = torch.randint(-(2**62), 2**62, (rows,), device="cuda", generator=generator)
    constants = (generate._KEY_STEP, generate._POSITION_STEP, *generate._MIX)
    checks, metrics = {}, {}
    for shape in ("peaked", "flat"):
        logits = torch.randn(rows, VOCAB, device="cuda", generator=generator) * (3.0 if shape == "peaked" else 0.1)
        if shape == "peaked":
            logits[torch.arange(rows), torch.randint(0, VOCAB, (rows,), device="cuda", generator=generator)] += 12
        agree = 0
        for position in range(20):
            positions = torch.full((rows,), 1000 + position, device="cuda", dtype=torch.long)
            agree += (
                (gumbel_argmax(logits, keys, positions, constants) == _reference(logits, keys, positions)).sum().item()
            )
        metrics[f"{shape}_agree"] = agree
        checks[f"{shape}_draws_match_torch"] = agree == 20 * rows
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(exact_world_size=1, prefix="looped_gumbel_triton", partial_state=False)(run)

if __name__ == "__main__":
    main()
