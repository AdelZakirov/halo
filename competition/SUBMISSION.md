# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: nebius, openrouter
- Team lead: @AdelZakirov
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

A fast-weight memory layer inside Inkling-2-Mini's loop (layer 11, a delta-rule matrix per head, S <- S + beta (v - S k) k^T) plus LoRA on attention and experts, trained with Halo. In a first conversation the model reads notes, a chat or a document of up to 12k words and writes it into the memory in one forward pass; nothing of it is kept as text. In a later conversation that holds only the question, the model answers from the memory: it gives the newer value of an overwritten fact and says it does not know when a fact was never written or was retracted. A learned gate opens the memory and the adapters only where they help, so with an empty memory the loss on ordinary text (code, English and Russian documents, chats) stays below the base model's. What a conversation leaves is an 8x256x256 matrix, 64 vectors and the keys it wrote, held apart from the weights; the trained layer and adapters are 1.37 GB on top of the base. The memory code is in memory/ and trains through Halo's trainer and its Inkling 2 support. The halo/ changes on this branch are the opt-inkling speedups, entered in that track, which the memory runs trained with.

## Result

On questions about an earlier conversation, asked in a new conversation that holds only the question, our model answers 0.849 of them right and the base Inkling-2-Mini 0.090. The number pools every question of 8 held-out sets: four kinds of first session (documents about invented things, UltraChat chats, texts of 15 domains, long texts of 1.5k to 12k words), each with questions written once by DeepSeek-V4-Pro and once by GPT-4o, the first 144 episodes of each (all of a long set). Some questions ask about a fact the session never gave or retracted, and the reply must then say the model does not know. A reply counts when `memory.scoring.settles` accepts it. Decoding is greedy with at most 96 new tokens, in bf16 on one H200. Our model was scored 3 times: the pooled share was 0.8487 each time, and single sets moved by up to 0.002 between runs. The base model was scored 3 times, pooled 0.0896 each time. The headline is the mean of the runs.

| Set | Questions | Base model | Our model | Base model, session in its prompt |
|---|---|---|---|---|
| documents about invented things, questions by DeepSeek-V4-Pro | 710 | 0.044 | 0.951 | 0.806 |
| documents about invented things, questions by GPT-4o | 720 | 0.049 | 0.915 | 0.838 |
| UltraChat chats, questions by DeepSeek-V4-Pro | 546 | 0.128 | 0.954 | 0.630 |
| UltraChat chats, questions by GPT-4o | 544 | 0.160 | 0.924 | 0.621 |
| texts of 15 domains, questions by DeepSeek-V4-Pro | 582 | 0.113 | 0.930 | 0.679 |
| texts of 15 domains, questions by GPT-4o | 569 | 0.109 | 0.914 | 0.677 |
| long texts, 1.5k to 12k words, questions by DeepSeek-V4-Pro | 2,288 | 0.078 | 0.782 | 0.826 |
| long texts, 1.5k to 12k words, questions by GPT-4o | 1,690 | 0.092 | 0.760 | 0.812 |

## How to reproduce

```bash
python -m memory.score pilgrim008/inkling-2-mini-session-memory --out out/memory && python -m memory.score base --out out/base
```

It needs one GPU and downloads the model, its memory layer and the eval sets from HuggingFace. We measured on H200: our model takes about 2 hours 10 minutes for all 8 sets and the base model about 16 hours. `--sets` scores a subset. The training of the model is in `competition/training-chain.md`.

## What it builds on

- Delta rule fast weights: Schlag, Irie and Schmidhuber 2021, https://arxiv.org/abs/2102.11174; DeltaNet, Yang et al. 2024, https://arxiv.org/abs/2406.06484
- chunk_delta_rule kernel from flash-linear-attention, https://github.com/fla-org/flash-linear-attention
- Self-study distillation from Cartridges, Eyuboglu et al. 2025, https://arxiv.org/abs/2506.06266

## Limits

Long first sessions are harder: on texts of 1.5k to 12k words the model answers 0.782 and 0.760 of the questions, against 0.91 to 0.95 on the shorter sets, and no text longer than 12k words was tested. The eval sets come from the same generation pipeline as the training data (other texts, other questions, overlaps removed), and their questions were written by DeepSeek-V4-Pro and GPT-4o; a person did not check them. The base model never sees the first session, so it can only guess; the table also gives the base model with the first session in its prompt as a reference, and our model beats that on the short sets but not on the long one. The settled rule accepts a reply that holds the answer in other words or a part of it; exact matches are lower. Scoring is greedy but not bit for bit repeatable across GPUs: our model's three runs differ by up to 0.002 on a set. Everything was measured on H200 GPUs, one conversation per memory, and the memory is read only by the trained layer that wrote it.

## Acknowledgment

- Rules read and accepted by: @AdelZakirov, 2026-12-02
