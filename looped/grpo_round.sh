#!/usr/bin/env bash
# One offline GRPO round of the looped gpt-oss, or of its LoRA control, in jobs. `sample` (in the vLLM image) draws 8
# rollouts of the policy for each problem of the round's slice of the problem file (GRPO_PROBLEMS a round, default 256),
# seeded by the round. `train` (in the Halo image) grades them into groups (looped.data groups) and runs looped.grpo from
# the round's starting policy. Round r reads the policy round r-1 wrote. `check` (in the vLLM image) samples SmallMath
# 4 times a problem at the rollouts' settings, for a quick look between rounds; looped.data grade scores it.
#   looped/grpo_round.sh sample <round> <start policy dir> <out dir> <model dir>
#   looped/grpo_round.sh train <round> <start policy dir> <out dir> <model dir> [looped.grpo overrides, e.g. --learning_rate=5e-4]
#   looped/grpo_round.sh check <round> <policy dir> <out dir> <model dir>
# The environment picks the run's settings (defaults: the low-effort loop runs):
#   GRPO_ARM       loop (the policy dir is a loop directory) or lora (an adapter directory, or `none` for the stock model)
#   GRPO_EFFORT    low or high: the problem files are <GRPO_SET>.jsonl and smallmath-prompts.jsonl, or their -high twins
#   GRPO_SET       the training problem file's stem (default teachable)
#   GRPO_MAX_TOKENS  the rollout cap (default 4096); the training window is 512 tokens longer
#   GRPO_LENGTH_WEIGHT  weight of the in-group length bonus in the reward (default 0, right or wrong alone)
#   GRPO_CUT_REWARD  when set, a rollout the cap cut scores this (0 to 1) instead of being left out
#   GRPO_DATA      the folder of the problem files (default data/looped/grpo, gpt-oss-20b's renders)
#   GRPO_RECIPE    the loop arm's recipe (default looped/recipes/grpo-t3.yaml, gpt-oss-20b)
set -euo pipefail
stage=${1:?sample or train}
round=${2:?round}
policy=${3:?start policy dir}
out=${4:?out dir}
model=${5:?model dir}
shift 5
data=${GRPO_DATA:-data/looped/grpo}
problems=${GRPO_PROBLEMS:-256}
arm=${GRPO_ARM:-loop}
effort=${GRPO_EFFORT:-low}
max_tokens=${GRPO_MAX_TOKENS:-4096}
suffix=$([[ $effort == low ]] && echo "" || echo "-$effort")
case $arm in
loop) serve=(--loop "$policy") recipe=${GRPO_RECIPE:-looped/recipes/grpo-t3.yaml} start=(--loop_init="$policy") ;;
lora)
    serve=() recipe=looped/recipes/grpo-lora.yaml start=()
    if [[ $policy != none ]]; then serve=(--lora "$policy") start=(--adapter_init="$policy"); fi
    ;;
*) echo "unknown GRPO_ARM $arm" >&2 && exit 2 ;;
esac
mkdir -p "$out"
case $stage in
sample)
    sed -n "$((round * problems + 1)),$(((round + 1) * problems))p" "$data/${GRPO_SET:-teachable}$suffix.jsonl" >"$out/prompts.jsonl"
    python3 -m looped.vllm_sample "$out/prompts.jsonl" "$out/rollouts.jsonl" --model "$model" "${serve[@]}" \
        --n 8 --max-tokens "$max_tokens" --max-model-len $((max_tokens + 512)) --seed "$round"
    ;;
train)
    export PYTHONPATH="looped/third_party:.${PYTHONPATH:+:$PYTHONPATH}"
    python -m looped.data groups --prompts "$out/prompts.jsonl" --responses "$out/rollouts.jsonl" \
        --tokenizer "$model" --reasoning-effort "$effort" --length-weight "${GRPO_LENGTH_WEIGHT:-0}" \
        ${GRPO_CUT_REWARD:+--cut-reward "$GRPO_CUT_REWARD"} --out "$out/groups.jsonl"
    # The dataset is a container field the CLI cannot override: the round trains from its own copy of the recipe.
    sed "s#^dataset: .*#dataset: $out/groups.jsonl#" "$recipe" >"$out/recipe.yaml"
    python -m looped.grpo "$out/recipe.yaml" "${start[@]}" --max_completion_length=$((max_tokens + 512)) \
        --output_dir="$out/output" "$@"
    ;;
check)
    python3 -m looped.vllm_sample "$data/smallmath-prompts$suffix.jsonl" "$out/smallmath.jsonl" --model "$model" \
        "${serve[@]}" --n 4 --max-tokens "$max_tokens" --max-model-len $((max_tokens + 512))
    ;;
*) echo "unknown stage $stage" >&2 && exit 2 ;;
esac
