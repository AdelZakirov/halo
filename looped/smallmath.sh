#!/usr/bin/env bash
# Scores gpt-oss-20b, stock or looped, on MathArena's SmallMath (600 problems) at medium reasoning effort: 4 samples a
# problem at temperature 1 and top-p 1, up to 12,288 tokens, sampled with vLLM (the halo:vllm-0.32.0 image) and graded
# with math-verify (the Halo image). Prints accuracy with a 95% bootstrap interval over problems, the mean response
# length and the share of responses that finished. Run it from the repository root of a host with docker and a GPU.
#   bash looped/smallmath.sh <base | loop directory | Hugging Face repo of one> <out dir> [seed, default 0]
set -euo pipefail
policy=${1:?base, a loop directory, or a Hugging Face repo holding one}
out=${2:?output directory}
seed=${3:-0}
halo_image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper}
vllm_image=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}
model=openai/gpt-oss-20b
mkdir -p "$out"
out=$(realpath "$out")
hf_home=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$hf_home"
mounts=(-v "$PWD:/workspace" -v "$out:$out" -v "$hf_home:/hf")

run() {  # run <image> <command...>: one container on the GPUs, the repository as its working directory
    local image=$1
    shift
    docker run --rm --gpus all --ipc=host -e HF_HOME=/hf -e PYTHONPATH=looped/third_party:. "${mounts[@]}" \
        -w /workspace "$image" "$@"
}

loop=()
variant=stock
if [[ $policy != base ]]; then
    variant=loop
    if [[ -d $policy ]]; then
        dir=$(realpath "$policy")
        mounts+=(-v "$dir:$dir")
    else
        dir=$(run "$halo_image" python -c \
            "from huggingface_hub import snapshot_download; print(snapshot_download('$policy'))" | tail -1)
    fi
    loop=(--loop "$dir")
fi

run "$halo_image" python -m looped.data prompts --source smallmath --reasoning-effort medium --tokenizer "$model" \
    --out "$out/prompts.jsonl"
run "$vllm_image" python3 -m looped.vllm_sample "$out/prompts.jsonl" "$out/responses-$variant-s$seed.jsonl" \
    --model "$model" "${loop[@]}" --n 4 --max-tokens 12288 --max-model-len 12800 --seed "$seed"
run "$halo_image" python -m looped.data grade --prompts "$out/prompts.jsonl" \
    --responses "$out/responses-$variant-s$seed.jsonl" --tokenizer "$model" --variant "$variant-s$seed" \
    --out "$out/graded-$variant-s$seed.jsonl"
run "$halo_image" python -m looped.compare "$out/graded-$variant-s$seed.jsonl" --reference "$variant-s$seed"
