# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @AdelZakirov
- Branch of the public fork that holds the final code: opt-inkling-attn

## What changed and why

Every change sits behind a HALO_ switch that is off by default, and run.command turns on the fourteen the result uses. Inkling 2 adds a relative-position logit band to its attention, which the base runs through FlexAttention. Halo now runs it on its own kernels: a Triton backward and FlashAttention 4's SM90 forward with the band added (halo/kernels/relative_logit_attention.py, halo/kernels/relative_logit_flash.py, third_party/flash_attn_cute). The far keys of the full-attention layers go to FA3, and a checkpointed layer reuses its forward's output when it recomputes. A checkpointing plan (halo/models/gradient_checkpointing_plan.py) measures the memory of each layer on the first step and checkpoints only as many layers as the GPU needs. Short rows then train with no recompute, and the decoder body runs as one CUDA graph (halo/models/body_graph.py). The memory for that comes from rebuilding Mini's fp32 loop messages and the relative logits in the backward, and from taking the routing gradient inside a Triton SwiGLU kernel so the expert output is not held. The experts run on a Triton grouped GEMM (halo/kernels/grouped_mm_triton.py). Each decoder layer's residual sums and norms run as compiled kernels that match the eager ones bit for bit, and the head computes only the rows that carry a label. The losses pass the kit's checks at every point.

## Result

On one H200, the reference row `inkling2-mini-sft-lora-1gpu` trains at 9,877.5 tokens/s/GPU with this submission and at 2,421.2 on the base commit bbf58212, a gain of x4.08. Both numbers are geometric means over the row's points. The row trains a LoRA on the text attention of thinkingmachines/Inkling-2-Mini for 25 steps with seed 42. The numbers come from one `compare.py run` of the whole row, which searched the largest batches on the base commit and ran 3 interleaved repeats per side after one discarded warm-up launch. All nine points both sides fit lie outside noise, and every repeat passes the kit's checks of the losses and of the batches each side trained. `competition/results` holds the run's `result.json` and its logs.

| Point | Base, tokens/s/GPU | This submission, tokens/s/GPU | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1,791.0 | 6,750.3 | x3.77 |
| seq 1k, largest batch that fits (16) | 2,526.5 | 11,164.8 | x4.42 |
| seq 2k, batch 1 | 2,194.9 | 9,173.3 | x4.18 |
| seq 2k, largest batch that fits (8) | 2,672.9 | 10,781.5 | x4.03 |
| seq 4k, batch 1 | 2,489.4 | 10,219.3 | x4.11 |
| seq 4k, largest batch that fits (5) | 2,696.7 | 10,270.5 | x3.81 |
| seq 8k, batch 1 | 2,543.8 | 11,056.6 | x4.35 |
| seq 8k, largest batch that fits (2) | 2,611.9 | 10,299.9 | x3.94 |
| seq 16k, batch 1, also its largest batch | 2,414.4 | 10,045.6 | x4.16 |

At 32k tokens with batch 1 the base runs out of memory in every launch, and this submission fits in every repeat with a peak of 114.6 GiB. Both of the row's 32k points run at batch 1, since the base fits no larger batch there, so they have no speedup and stay out of the gain. The checkpointing plan keeps more activations in memory where they fit. The submission's peak is higher at batch 1: 61.3 against 53.6 GiB at 1k tokens, and 120.2 against 84.2 GiB at 8k. It is lower at 4k tokens with batch 5, 122.3 against 136.6 GiB.

## How to reproduce

```bash
HALO_INKLING2_COMPILE=1 HALO_GRADIENT_CHECKPOINTING_PLAN=auto HALO_CUDA_GRAPH_BODY=1 HALO_GROUPED_MM_TRITON=1 HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION=0.97 HALO_RELATIVE_LOGIT_FLASH_FORWARD=1 HALO_INKLING2_FUSED_LAYERS=1 HALO_INKLING2_FUSED_NORMS=1 HALO_INKLING2_SWIGLU_KERNEL=1 HALO_INKLING2_MESSAGE_RECOMPUTE=1 HALO_INKLING2_RELATIVE_LOGIT_RECOMPUTE=1 HALO_INKLING2_SWIGLU_ROUTING_GRADIENT=1 HALO_TRAIN_MODE_CACHE=1 HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Run it in the Halo Hopper image from the root of the checkout. It needs one GPU; we measured on an H200, where it takes about 2 minutes. The `HALO_` variables switch the submission's changes on. The base commit does not read them, so the same command measures the base.

## What it builds on

- [FlashAttention 4](https://github.com/Dao-AILab/flash-attention) (flash-attn-4 4.0.0b37, BSD-3-Clause): its SM90 forward kernel in the CuTe DSL is vendored in `third_party/flash_attn_cute` with its LICENSE and AUTHORS. This submission adds Inkling 2's relative-logit band, a first key per query and a sink per row to it.

## Limits

Measured only on the reference row inkling2-mini-sft-lora-1gpu, on one H200 (H100 during development); the switches change Inkling 2 only. The plan keeps activations where they fit, so peak memory is higher at batch 1: 61.3 against 53.6 GiB at 1k tokens and 120.2 against 84.2 GiB at 8k. The CUDA graph captures only when no decoder layer is checkpointed and the rows carry no padding. With the far keys on FA3 two launches are not bit for bit equal, because FA3's backward accumulates with atomics. The step-1 gradient norm at 4k and 8k tokens, batch 1, is 2.3 and 1.2 against the base's 0.3 and 0.2 (printed by the kit, not judged): we compared all 48 relative-logit calls of that step with an fp64 reference and found them as accurate as the Triton forward; the jump comes from a few tokens amplified through Mini's second-pass message gates, and steps 2 to 25 follow the base.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AdelZakirov, 2026-12-02
