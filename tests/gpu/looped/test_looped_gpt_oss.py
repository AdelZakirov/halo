#!/usr/bin/env python
"""The looped gpt-oss-20b on one GPU (bf16, eager attention with sinks, grouped expert GEMMs) passes check_loop with
layers 8 to 15 looped."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

from halo.model_loading.finalization import finalize_loaded_model
from tests.common.harness import gpu_test_main
from tests.gpu.looped.loop_checks import check_loop

MODEL = "openai/gpt-oss-20b"


@torch.no_grad()
def run(ctx) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        quantization_config=Mxfp4Config(dequantize=True),
        attn_implementation="eager",
        experts_implementation="grouped_mm",
        device_map="cuda",
    ).eval()
    finalize_loaded_model(model)
    return check_loop(model, tokenizer, start=8, end=16)


main = gpu_test_main(exact_world_size=1, prefix="looped_gpt_oss", partial_state=False)(run)

if __name__ == "__main__":
    main()
