# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-3-270m-it
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @AdelZakirov
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

The question was how far the smallest Gemma goes on a narrow, high-volume business task. Product attribute extraction
(offer title and description in, attribute values as JSON out) runs millions of times in catalogs, marketplaces and
price comparison, where the cost and speed of each call matter more than breadth. `extract/` fully fine-tunes
gemma-3-270m-it with Halo's SFT trainer (`extract/recipes/sft-gemma3-270m.yaml`, 3 epochs, one H200, 10 minutes) on
28,454 offers: 789 human-labeled WDC-PAVE training offers and 27,665 web offers from the WDC product corpus, labeled
by DeepSeek-V4-Flash through Hugging Face Inference Providers for $20 of credits. Every offer appears once with the
attribute names given and once without a schema. `extract/decontaminate.py` removed 93 offers that equal or nearly
equal a test offer.

## Result

WDC-PAVE test set (354 offers), micro F1 over exact attribute values with the benchmark's own counting, greedy
decoding with vLLM 0.32.0 on one H200, three runs a side:

| | google/gemma-3-270m-it | fine-tuned |
|---|---|---|
| attribute names given, mean of 3 | 0.1838 | 0.8871 |
| names given, runs 0 / 1 / 2 | 0.1827 / 0.1849 / 0.1839 | 0.8876 / 0.8874 / 0.8862 |
| no schema, runs 0 / 1 / 2 | 0.0 / 0.0 / 0.0 | 0.8605 / 0.8617 / 0.8625 |

Without a schema the base model invents its own keys and states no attribute. Quantized to 8 bits, the model scores
0.885 with names given and 0.859 without a schema through llama.cpp on a desktop Intel Core i7-13700 with no GPU.

## How to reproduce

```bash
bash extract/eval.sh pilgrim008/gemma-3-270m-product-attributes out/tuned 0 && bash extract/eval.sh base out/base 0
```

It needs docker and one GPU, pulls the public `halo:vllm-0.32.0` image and downloads the test set, checking its
sha256. On an H200 it takes about 3 minutes. The base model is gated on the Hub: set `HF_TOKEN` of an account that
accepted the Gemma license. Training: `python scripts/training/sft.py extract/recipes/sft-gemma3-270m.yaml
--output_dir=<dir>`, with the data from
[pilgrim008/gemma-3-270m-product-attributes-data](https://huggingface.co/datasets/pilgrim008/gemma-3-270m-product-attributes-data).

## What it builds on

Nothing beyond the published model, data and benchmark: google/gemma-3-270m-it, the WDC-PAVE benchmark and its
evaluation counting ([wbsg-uni-mannheim/wdc-pave](https://github.com/wbsg-uni-mannheim/wdc-pave)), the Web Data
Commons Large-Scale Product Corpus 2020, and DeepSeek-V4-Flash as the labeling teacher.

## Limits

One benchmark, five product categories, English offers only. Without a schema the model names only the attributes of
these five categories. Most remaining errors are span boundaries the teacher's labels share (Mugs or Mug). Larger
models trained on the same data score higher with names given: Qwen3.5-0.8B 0.910 and Gemma 3 1B 0.905. Two rounds
of offline GRPO, labels settled by DeepSeek-V4-Pro, decoding constrained to spans of the offer and weight averaging
each stayed within noise on dev and were not kept.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AdelZakirov, 2026-12-02
