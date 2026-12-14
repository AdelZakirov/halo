# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @AdelZakirov
- Branch of the public fork that holds the final code: opt-inkling-attn

## What changed and why

Every change sits behind a HALO_ switch that is off by default, and run.command turns on the twenty-two the result uses. Inkling-2-Mini's experts are frozen under this LoRA. On SM100 each expert weight is cast to e4m3 once at load, in 128x128 blocks with UE8M0 scales, and the expert FFN runs on DeepGEMM's grouped FP8 GEMM. A Triton SwiGLU writes the FP8 operand and returns the routing weight's gradient, so no expert output is held, and the bf16 expert weights leave the GPU (halo/kernels/lowp/frozen_expert_fp8.py). The router's projection, sigmoid, biased top-k and renormalization run as one Triton kernel on tensor cores, and its backward reads only the router rows of the selected experts (halo/kernels/sigmoid_topk_routing.py). Inkling 2 adds a relative-position logit band to its attention, which the base runs through FlexAttention. Halo now runs it on its own kernels: a Triton forward and FlashAttention 4's SM100 backward with a score_mod that adds the band (halo/kernels/relative_logit_attention.py, halo/kernels/relative_logit_flash_backward.py). The far keys of the full-attention layers run on FlashAttention 4, inside the decoder body's CUDA graph too. A checkpointing plan (halo/models/gradient_checkpointing_plan.py) measures the memory of each layer on the first step and checkpoints only as many layers as the GPU needs. Short rows then train with no recompute, and the decoder body runs as one CUDA graph (halo/models/body_graph.py). Mini's fp32 loop messages and the relative logits are rebuilt in the backward instead of held. Each decoder layer's residual sums and norms run as compiled kernels, and the attention residual sums in fp32 on B300, whose SM103 runs fp64 at a small fraction of its fp32 rate. The head computes only the rows that carry a label. The tokens and the output gradient are cast to e4m3 once per token and written to each of the token's expert rows, with the scales already in DeepGEMM's packed layout. PEFT's LoRA scaling runs inside the B GEMMs as their alpha, and the adapter's products are added to the base output and input gradient inside those GEMMs. The relative-logit backward zeroes only the gradient slots no key reaches. The losses pass the kit's checks at every point.

## Result

On one B300, the reference row `inkling2-mini-sft-lora-1gpu` trains at 21,314.9 tokens/s/GPU with this submission and at 3,288.7 on the base commit bbf58212, a gain of x6.48. Both numbers are geometric means over the row's points. The row trains a LoRA on the text attention of thinkingmachines/Inkling-2-Mini for 25 steps with seed 42. The numbers come from one `compare.py run` of the whole row. It searched the largest batches on the base commit and ran 3 interleaved repeats per side after one discarded warm-up launch per side. Its six lengths ran at the same time on six Modal B300s, one length per GPU, into one output folder. A last run read every launch back and wrote the result, as the manifest's notes say. All eleven measured points lie outside noise, and every repeat passes the kit's checks of the losses and of the batches each side trained. Both of the row's 32k points run at batch 1, the largest batch the base fits there, so they are one measurement. `competition/results` holds the run's `result.json`, its report and every job's log.

| Point | Base, tokens/s/GPU | This submission, tokens/s/GPU | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 1,262.5 | 13,160.1 | x10.42 |
| seq 1k, largest batch that fits (32) | 3,375.1 | 25,850.4 | x7.65 |
| seq 2k, batch 1 | 2,847.6 | 16,880.3 | x5.92 |
| seq 2k, largest batch that fits (16) | 3,825.2 | 24,217.1 | x6.33 |
| seq 4k, batch 1 | 3,898.2 | 21,915.5 | x5.62 |
| seq 4k, largest batch that fits (12) | 3,893.9 | 22,667.7 | x5.82 |
| seq 8k, batch 1 | 3,944.9 | 23,923.2 | x6.06 |
| seq 8k, largest batch that fits (6) | 3,928.6 | 22,389.7 | x5.69 |
| seq 16k, batch 1 | 3,715.9 | 24,081.6 | x6.48 |
| seq 16k, largest batch that fits (3) | 3,705.2 | 21,927.8 | x5.91 |
| seq 32k, batch 1 | 3,237.8 | 21,114.9 | x6.52 |
| seq 32k, largest batch that fits (1) | 3,237.8 | 21,114.9 | x6.52 |

## How to reproduce

```bash
HALO_INKLING2_COMPILE=1 HALO_GRADIENT_CHECKPOINTING_PLAN=auto HALO_CUDA_GRAPH_BODY=1 HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION=0.97 HALO_INKLING2_FUSED_LAYERS=1 HALO_INKLING2_FUSED_NORMS=1 HALO_INKLING2_SWIGLU_KERNEL=1 HALO_INKLING2_MESSAGE_RECOMPUTE=1 HALO_INKLING2_RELATIVE_LOGIT_RECOMPUTE=1 HALO_INKLING2_SWIGLU_ROUTING_GRADIENT=1 HALO_TRAIN_MODE_CACHE=1 HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT=1 HALO_FROZEN_EXPERTS_FP8=1 HALO_RELATIVE_LOGIT_FLASH_BACKWARD=1 HALO_INKLING2_ROUTER_KERNEL=1 HALO_LORA_FOLDED_SCALING=1 HALO_LORA_FOLDED_SUMS=1 HALO_INKLING2_RESIDUAL_SPLIT_GRADIENTS=1 HALO_MOE_ROUTE_SORT_SMALL_BLOCKS=1 HALO_FROZEN_EXPERTS_FP8_PACKED_OPERANDS=1 HALO_RELATIVE_LOGIT_UNFILLED_GRADIENT=1 HALO_RELATIVE_LOGIT_FAR_KEYS_IN_GRAPHS=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Run it in the Halo Blackwell image from the root of the checkout. It needs one GPU; we measured on a B300 on Modal, where it takes about 3 minutes. The `HALO_` variables switch the submission's changes on. The base commit does not read them, so the same command measures the base.

## What it builds on

- FlashAttention 4 (flash-attn-4 4.0.0b37, https://github.com/Dao-AILab/flash-attention, BSD-3-Clause): its SM90 forward kernel in the CuTe DSL, vendored in third_party/flash_attn_cute with its LICENSE and AUTHORS; the B300 path calls its SM100 kernels from the Halo image, the backward with a score_mod that adds Inkling 2's relative-logit band
- newjordan's public opt-inkling submission (https://github.com/newjordan/halo, branch opt-inkling): the idea of the fused router, whose logits run on tensor cores and whose backward reads only the router rows of the selected experts; the code here is our own

## Limits

Measured only on the reference row inkling2-mini-sft-lora-1gpu, on Modal B300s, one per job; the switches change Inkling 2 only. The FP8 experts run on SM100 GPUs only, with frozen bf16 experts on one rank, and refuse trained experts, expert LoRA and expert parallelism. The router kernel refuses routing replay, a trained router and group-limited routing. The expert FFN computes in FP8 (e4m3 with block scales), so its outputs and gradients differ from the base's bf16 ones by rounding; the losses pass the kit's checks at every point. The plan keeps activations where they fit, so peak memory is higher at some points. At 4k, 8k and 16k tokens with batch 1 the head peaks at 75.2, 118.9 and 206.6 GiB against the base's 66.7, 84.2 and 119.1. It peaks at 244.1 against 189.0 GiB at 1k tokens with batch 32 and at 32k tokens, and at 2k tokens with batch 16. The CUDA graph captures only when no decoder layer is checkpointed and the rows carry no padding. The base's speed at the short batch-1 points depends on the host CPU, so their gains vary from host to host: in this run the base trained 1k tokens at batch 1 at 1,262.5 tokens/s and 2k tokens at 2,847.6, against 2,305.4 and 2,280.8 in the run of our first B300 submission. Against that run's base mean of 3,400.6 tokens/s this head's 21,314.9 would be x6.27. Two launches are not bit for bit equal: FlashAttention 4's backward adds up the query gradient with atomics.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AdelZakirov, 2026-12-02
