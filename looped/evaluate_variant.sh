#!/usr/bin/env bash
# Evaluates one variant, one looped.evaluate call per group: SmallMath (600 integer-answer problems from 2026 contests
# over six difficulty levels, the main set) and MATH-500 at 4 samples, the 2026 contests (AIME 2026, HMMT Feb 2026,
# HMMT Nov 2025) at 8, all at reasoning budgets 256-4096, and the MMLU-Pro subset at 2 samples and one budget of 4096.
# Records land in <out>/<variant>-<group>.jsonl; EVAL_GROUPS (default "smallmath math500 contests mmlu") picks groups.
# Batches are as large as an H100's 94 GB holds at each group's response lengths: a batch waits for its longest
# response. Every batch shrinks with the passes to keep the KV cache at the stock model's size: every pass past the
# first caches 4 more full-attention layers beside the base's 12.
# Cut responses continue all at once from their full length, so their batches hold at most the cache positions a
# long batch holds: long_batch rows of ~4,600. EVAL_BATCH_SCALE (default 1) multiplies every batch, 2 on an H200.
#   looped/evaluate_variant.sh <out> <variant> --model openai/gpt-oss-20b [--loop <dir|repo> --passes T | --adapter <dir>]
set -euo pipefail
out=${1:?out dir}
variant=${2:?variant}
shift 2
mkdir -p "$out"
passes=1
args=("$@")
for i in "${!args[@]}"; do
    if [[ ${args[$i]} == --passes ]]; then passes=${args[$((i + 1))]}; fi
done
scale=${EVAL_BATCH_SCALE:-1}
long_batch=$((scale * 256 * 12 / (12 + 4 * (passes - 1))))
short_batch=$((scale * 1024 * 12 / (12 + 4 * (passes - 1))))
export PYTHONPATH="looped/third_party${PYTHONPATH:+:$PYTHONPATH}"
for group in ${EVAL_GROUPS:-smallmath math500 contests mmlu}; do
    case $group in
    smallmath) flags=(--sets smallmath --samples 4 --batch-size "$long_batch") ;;
    math500) flags=(--sets math500 --samples 4 --batch-size "$short_batch") ;;
    contests) flags=(--sets aime_2026,hmmt_feb_2026,hmmt_nov_2025 --samples 8 --batch-size "$long_batch") ;;
    mmlu) flags=(--sets mmlu_pro --samples 2 --budgets 4096 --batch-size "$short_batch") ;;
    *) echo "unknown group $group" >&2 && exit 2 ;;
    esac
    python -m looped.evaluate --variant "$variant" "${flags[@]}" --continuation-tokens "$((long_batch * 4608))" \
        --out "$out/$variant-$group.jsonl" "$@"
done
