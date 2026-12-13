# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @AdelZakirov
- Branch of the public fork that holds the final code: looped-gpt-oss

## What changed and why

gpt-oss-20b answers harder math better when it reasons longer. We wanted part of that gain from depth instead of
length. `looped/model.py` makes the frozen model run its decoder layers 8 to 15 three times per token. A bridge of 56M
fp32 parameters joins the passes: a rank-1536 mix of the block's input and the previous pass, a pass embedding, a tanh
gate that starts at zero, so the untrained loop gives the base model's logits bit for bit, and rank-128 attention
adapters on passes 2 and 3. The first pass stays the stock model. Each extra pass keeps its own KV-cache slots, and
`looped/vllm_loop.py` serves the loop in vLLM.

Training uses Halo's trainers in four stages on one H200:
1. Self-distillation with Halo's SFT trainer (`looped/recipes/loop-t3.yaml`) on gpt-oss-20b's own shortest correct
   solutions to DAPO-Math-17k problems. The problems are cleared of every eval set.
2. Stock rollouts pick the problems the model solves 20 to 80% of the time.
3. GRPO round 0 with Halo's offline GRPO trainer (`looped/grpo.py`, `looped/grpo_round.sh`) on 8 of the loop's own
   medium-effort rollouts per problem. A right answer scores 1, a wrong one 0, and a response the 12,288-token cap
   cut scores 0.5.
4. GRPO round 1 from round 0. This is the submitted loop.

## Result

SmallMath (600 problems) at medium reasoning effort, 4 samples a problem at temperature 1, up to 12,288 tokens,
seeds 0, 1 and 2 for both sides:

| | stock gpt-oss-20b | looped |
|---|---|---|
| accuracy, mean of 3 seeds | 0.5847 | 0.5874 |
| seed 0 / 1 / 2 | 0.5867 / 0.5804 / 0.5871 | 0.5863 / 0.5858 / 0.5900 |
| mean response length, tokens | 6192 | 4501 |
| responses finished inside the cap | 0.6854 | 0.8926 |

The paired difference over the three seeds is +0.0026, with a 95% interval of [-0.0074, +0.0129] and p = 0.63: the
same accuracy with 27% fewer tokens.

## How to reproduce

```bash
bash looped/smallmath.sh pilgrim008/gpt-oss-20b-looped out/loop 0 && bash looped/smallmath.sh base out/stock 0
```

It needs docker and one GPU, and pulls the public Halo and vLLM images. The third argument is the seed. On an H200 the
loop takes about 27 minutes and stock about 21.

## What it builds on

The idea of looping middle layers of a frozen MoE through a small gated bridge comes from
[sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B). Training problems
come from DAPO-Math-17k (Apache-2.0); answers are graded with math-verify (Apache-2.0), vendored in
`looped/third_party` with its dependencies.

## Limits

The loop saves tokens but no compute. A loop token costs about 1.67 stock tokens, so the 27% shorter responses cost
about 22% more GPU time: 27 minutes against 21 for the SmallMath run. Among the answers it finishes, 66% are right
against 85% for stock, so part of the shortening is stopping early with a guess, which the 0.5 reward for a cut
response allows. Accuracy is equal to stock. Only SmallMath at medium effort was measured for the final loop, and
GRPO rounds past the submitted one collapse into guessing.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AdelZakirov, 2026-12-02
