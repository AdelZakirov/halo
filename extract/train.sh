#!/bin/bash
# train.sh <sft jsonl> <run dir> [recipe overrides...]: trains the base model (Qwen3.5-0.8B by default) on one GPU with the extractor recipe into
# <run dir>/model (its last epoch's checkpoint), ready for serve_eval.sh
# (a run that keeps the vision tower needs the base's processor files beside it, which the checkpoint lacks).
set -eu
data=$1; dir=$2; shift 2
base=${PAVE_BASE:?set PAVE_BASE to the base model snapshot}
mkdir -p "$dir"
start=$(date +%s)
# PAVE_ASSISTANT: the base's assistant-turn prefix as a YAML string body, for a template that is not ChatML.
edits=(-e "s|^dataset: .*|dataset: $data|")
d=$'\001'  # sed delimiter that no template holds (ChatML holds "|")
[ -n "${PAVE_ASSISTANT:-}" ] && edits+=(-e "s${d}^assistant_message_template: .*${d}assistant_message_template: \"${PAVE_ASSISTANT//\\/\\\\}\"${d}")
sed "${edits[@]}" extract/recipes/sft-qwen35-08b.yaml > "$dir/recipe.yaml"
python scripts/training/sft.py "$dir/recipe.yaml" --model_name_or_path="$base" --output_dir="$dir/checkpoints" "$@" \
    > "$dir/train.log" 2>&1
last=$(ls -d "$dir"/checkpoints/checkpoint-* | sort -t- -k2 -n | tail -1)
mv "$last" "$dir/model"
files=(chat_template.jinja)
grep -q ConditionalGeneration "$dir/model/config.json" && files+=(preprocessor_config.json video_preprocessor_config.json)
for f in "${files[@]}"; do
    [ -e "$dir/model/$f" ] || [ ! -e "$base/$f" ] || cp "$base/$f" "$dir/model/"
done
echo "train seconds $(( $(date +%s) - start ))"
