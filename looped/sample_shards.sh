#!/usr/bin/env bash
# Runs looped.vllm_sample over a prompt file on several GPUs of one node at once: the file is cut into one contiguous
# shard per GPU, each shard samples in its own process with the seeds the whole file would give it (--first-index), and
# the shards' responses are joined into the output in shard order. A rerun resumes every shard. Shard i runs on the
# i-th GPU of CUDA_VISIBLE_DEVICES when it is set (as a scheduler sets it), else on GPU i.
#   bash looped/sample_shards.sh <gpus> <prompts.jsonl> <responses.jsonl> <looped.vllm_sample options...>
set -euo pipefail
gpus=${1:?number of GPUs}
prompts=${2:?prompt file}
out=${3:?output file}
shift 3
total=$(wc -l <"$prompts")
size=$(((total + gpus - 1) / gpus))
IFS=, read -ra devices <<<"${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((gpus - 1)))}"
if ((${#devices[@]} < gpus)); then
    echo "$gpus shards need $gpus GPUs; CUDA_VISIBLE_DEVICES holds ${#devices[@]}" >&2
    exit 2
fi
pids=()
for shard in $(seq 0 $((gpus - 1))); do
    first=$((shard * size))
    sed -n "$((first + 1)),$((first + size))p" "$prompts" >"$out.shard$shard.prompts"
    CUDA_VISIBLE_DEVICES=${devices[$shard]} python3 -m looped.vllm_sample "$out.shard$shard.prompts" "$out.shard$shard" \
        --first-index "$first" "$@" >"$out.shard$shard.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then
    echo "a shard failed: see $out.shard*.log" >&2
    exit 1
fi
cat $(for shard in $(seq 0 $((gpus - 1))); do echo "$out.shard$shard"; done) >"$out"
rm -f "$out".shard*.prompts
