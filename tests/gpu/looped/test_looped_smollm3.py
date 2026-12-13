#!/usr/bin/env python
"""The looped SmolLM3-3B on one GPU (bf16, SDPA attention) passes check_loop with layers 12 to 23 looped."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.finalization import finalize_loaded_model
from tests.common.harness import gpu_test_main
from tests.gpu.looped.loop_checks import check_loop

MODEL = "HuggingFaceTB/SmolLM3-3B"


@torch.no_grad()
def run(ctx) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    finalize_loaded_model(model)
    return check_loop(model, tokenizer, start=12, end=24)


main = gpu_test_main(exact_world_size=1, prefix="looped_smollm3", partial_state=False)(run)

if __name__ == "__main__":
    main()
