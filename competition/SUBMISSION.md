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

We trained with Halo a fast-weight memory layer inside Inkling-2-Mini's loop, plus LoRA on attention and experts. The memory is a delta-rule matrix per head after layer 11, S <- S + beta (v - S k) k^T. In a first conversation the model reads a chat, notes or a document of up to 12k words and writes it into the memory in one forward pass; nothing of it is kept as text. In a later conversation that holds only the question, the model answers from the memory: it gives the newer value of an overwritten fact and says it does not know when a fact was never written or was retracted. The last two training stages teach it chats in which the user talks about themselves and later asks "What's my dog's name?". Those chats are mixed with the earlier data and with ordinary questions it must answer as the base model would. A learned gate opens the memory and the adapters only where they help. After training we scaled by 3 the gate's weight on how much the memory read, a term that is zero in a first conversation. What a conversation leaves is an 8x256x256 matrix, 64 vectors and the keys it wrote, held apart from the weights; the trained layer and adapters are 1.37 GB on top of the base. The memory code is in memory/ and trains through Halo's trainer and its Inkling 2 support. The halo/ changes on this branch are the opt-inkling speedups, entered in that track, which the memory runs trained with.

## Result

On questions about an earlier conversation, asked in a new conversation that holds only the question, our model answers 0.839 of them right and the base Inkling-2-Mini 0.090. The number pools every question of 8 held-out sets, the first 144 episodes of each. They are four kinds of first session (documents about invented things, UltraChat chats, texts of 15 domains, long texts of 1.5k to 12k words), each with questions written once by DeepSeek-V4-Pro and once by GPT-4o. Some questions ask about a fact the session never gave or retracted, and the reply must then say the model does not know. A reply counts when `memory.scoring.settles` accepts it. Decoding is greedy with at most 96 new tokens, in bf16. Our model was scored 3 times and gave 0.8388 each time. The base model was scored 3 times on an earlier version of the eval files and gave 0.0896 each time. About 50 questions changed when overlapping texts were removed, so we scored it again on the four sets whose questions changed and on the long-set episodes it had not seen, joined to its earlier replies; on the current questions it pools 0.0896 again.

| Set | Questions | Base model | Our model | Base model, session in its prompt |
|---|---|---|---|---|
| documents about invented things, questions by DeepSeek-V4-Pro | 710 | 0.044 | 0.935 | 0.806 |
| documents about invented things, questions by GPT-4o | 720 | 0.049 | 0.908 | 0.838 |
| UltraChat chats, questions by DeepSeek-V4-Pro | 547 | 0.128 | 0.934 | 0.630 |
| UltraChat chats, questions by GPT-4o | 545 | 0.162 | 0.925 | 0.621 |
| texts of 15 domains, questions by DeepSeek-V4-Pro | 582 | 0.119 | 0.907 | 0.679 |
| texts of 15 domains, questions by GPT-4o | 570 | 0.098 | 0.898 | 0.677 |
| long texts, 1.5k to 12k words, questions by DeepSeek-V4-Pro | 2,300 | 0.079 | 0.773 | 0.826 |
| long texts, 1.5k to 12k words, questions by GPT-4o | 1,701 | 0.093 | 0.757 | 0.812 |

The last column is a reference, measured once on the eval files before 21 overlapping texts were removed, so about 50 of its questions differ. On 144 held-out chats in which the user talks about themselves (`--sets eval-persona`, 1,283 questions, not in the headline) our model answers 0.924, and our previous version, trained without the last two stages, 0.649.

## How to reproduce

```bash
python -m memory.score pilgrim008/inkling-2-mini-session-memory --out out/memory && python -m memory.score base --out out/base
```

It needs one GPU and downloads the model, its memory layer and the eval sets from HuggingFace. The long sets need an H200, on which our model takes about 2 hours 10 minutes for all 8 sets and the base model about 16 hours. `--sets` scores a subset, and `python -m memory.talk` runs a chat with the memory. The training of the model is in `competition/training-chain.md`.

## What it builds on

- Delta rule fast weights: Schlag, Irie and Schmidhuber 2021, https://arxiv.org/abs/2102.11174; DeltaNet, Yang et al. 2024, https://arxiv.org/abs/2406.06484
- chunk_delta_rule kernel from flash-linear-attention, https://github.com/fla-org/flash-linear-attention
- Self-study distillation from Cartridges, Eyuboglu et al. 2025, https://arxiv.org/abs/2506.06266

## Limits

Long first sessions are harder: on texts of 1.5k to 12k words the model answers 0.773 and 0.757 of the questions, against 0.90 to 0.94 on the shorter sets. No text longer than 12k words was tested. The eval sets come from the same generation pipeline as the training data (other texts, other questions, overlaps removed), and their questions were written by DeepSeek-V4-Pro and GPT-4o; a person did not check them. The gate's scale of 3 was chosen on the first 48 episodes of the six short eval sets (0.932 against 0.927 at 2 and 0.928 at 5). The settled rule accepts a reply that holds the answer in other words or a part of it; exact matches are lower. One memory holds one conversation: the model was always trained from an empty memory, and several conversations written into one memory one after another do not work. The memory is read only by the trained layer that wrote it.

## Acknowledgment

- Rules read and accepted by: @AdelZakirov, 2026-12-02
