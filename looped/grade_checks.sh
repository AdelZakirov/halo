#!/usr/bin/env bash
# Grades the GRPO chain's SmallMath checks that exist (stock, the SFT loop, rounds 0-9) and compares them to stock.
#   looped/grade_checks.sh <grpo runs dir> <model dir>
set -euo pipefail
dir=${1:?grpo runs dir}
model=${2:?model dir}
export PYTHONPATH="looped/third_party:.${PYTHONPATH:+:$PYTHONPATH}"
files=()
for variant in stock sft r0 r1 r2 r3 r4 r5 r6 r7 r8 r9; do
    if [[ $variant == stock ]]; then responses=$dir/stock-smallmath.jsonl; else responses=$dir/$variant/smallmath.jsonl; fi
    [[ -s $responses ]] || continue
    python -m looped.data grade --prompts data/looped/grpo/smallmath-prompts.jsonl --responses "$responses" \
        --tokenizer "$model" --variant "$variant" --out "$dir/graded-$variant.jsonl"
    files+=("$dir/graded-$variant.jsonl")
done
python -m looped.compare "${files[@]}" --reference stock --out "$dir/comparison.json"
