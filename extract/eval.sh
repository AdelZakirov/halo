#!/usr/bin/env bash
# Scores a model on the WDC-PAVE test set (354 product offers, micro F1 over exact attribute values, the benchmark's
# own counting) in both prompt modes: fields (the attribute names are given) and auto (no schema). Greedy decoding
# with vLLM (the halo:vllm-0.32.0 image), so the seed only labels the run. Run it from the repository root of a host
# with docker and a GPU:
#   bash extract/eval.sh <base | model directory | Hugging Face repo> <out dir> [seed, default 0]
# base is google/gemma-3-270m-it, which the Hub serves only to an account that accepted the Gemma license: set HF_TOKEN.
# The fine-tuned model needs no token.
set -euo pipefail
model=${1:?base, a model directory, or a Hugging Face repo}
out=${2:?output directory}
seed=${3:-0}
vllm_image=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}
test_url=https://raw.githubusercontent.com/wbsg-uni-mannheim/wdc-pave/main/data/processed_datasets/wdc_with_all_attributes/test.jsonl
test_sha=c42d359c5c02b8f6d3699aababbe1ba50c1913a5f214995f77c542dfb27b38c5
[[ $model == base ]] && model=${BASE_MODEL:-google/gemma-3-270m-it}
mkdir -p "$out"
out=$(realpath "$out")
hf_home=${HF_HOME:-$HOME/.cache/huggingface}
mkdir -p "$hf_home"
mounts=(-v "$PWD:/workspace" -v "$out:$out" -v "$hf_home:/hf")
if [[ -d $model ]]; then
    model=$(realpath "$model")
    mounts+=(-v "$model:$model")
fi
[[ -f $out/test.jsonl ]] || curl -fsSL "$test_url" -o "$out/test.jsonl"
echo "$test_sha  $out/test.jsonl" | sha256sum -c --quiet
docker run --rm --gpus all --ipc=host -e HF_HOME=/hf -e HF_TOKEN="${HF_TOKEN:-}" "${mounts[@]}" -w /workspace \
    "$vllm_image" bash -c '
        set -euo pipefail
        . extract/serve.sh
        start_server "$0" "$1/vllm.log"
        run=(python3 extract/pave.py run --test "$1/test.jsonl" --base-url http://localhost:$port/v1 --model m
             --workers 128 --extra "{\"seed\": $2}")
        "${run[@]}" --mode fields --out "$1/test-fields-s$2.jsonl"
        "${run[@]}" --mode auto --out "$1/test-auto-s$2.jsonl"
        kill $server
        python3 extract/pave.py score "$1/test-fields-s$2.jsonl" "$1/test-auto-s$2.jsonl"' "$model" "$out" "$seed"
