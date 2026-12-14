#!/bin/bash
# One offline GRPO round of the extractor, in two jobs:
#   extract/grpo_round.sh sample <policy dir> <labeled offers> <round dir> [seed]   (vLLM image)
#   extract/grpo_round.sh train <policy dir> <labeled offers> <round dir> [recipe overrides]   (Halo image)
# sample draws GRPO_N (default 8) rollouts a prompt at GRPO_TEMPERATURE (default 1), in both prompt modes; train groups them by reward
# (extract/grpo.py) and trains the policy on them with extract/recipes/grpo-extract.yaml into <round dir>/model.
set -euo pipefail
stage=$1; policy=$2; offers=$3; dir=$4; shift 4
mkdir -p "$dir"
case $stage in
sample)
    . extract/serve.sh
    start_server "$policy" "$dir/vllm.log"
    python3 extract/grpo.py sample --offers "$offers" --base-url http://localhost:$port/v1 --n "${GRPO_N:-8}" --temperature "${GRPO_TEMPERATURE:-1.0}" \
        --seed "${1:-0}" --out "$dir/rollouts.jsonl"
    kill $server
    ;;
train)
    python3 extract/grpo.py groups --offers "$offers" --rollouts "$dir/rollouts.jsonl" --out "$dir/groups.jsonl"
    sed "s|^dataset: .*|dataset: $dir/groups.jsonl|" extract/recipes/grpo-extract.yaml > "$dir/recipe.yaml"
    python scripts/training/grpo/offline.py "$dir/recipe.yaml" --model_name_or_path="$policy" \
        --output_dir="$dir/checkpoints" "$@" > "$dir/train.log" 2>&1
    mv "$(ls -d "$dir"/checkpoints/checkpoint-* | sort -t- -k2 -n | tail -1)" "$dir/model"
    for f in chat_template.jinja tokenizer_config.json tokenizer.json special_tokens_map.json; do
        [ -e "$dir/model/$f" ] || [ ! -e "$policy/$f" ] || cp "$policy/$f" "$dir/model/"
    done
    ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
