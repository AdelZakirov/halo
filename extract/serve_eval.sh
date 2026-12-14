#!/bin/bash
# serve_eval.sh <model dir> <out prefix> [modes...]: serves one model with vLLM on this job's GPU and scores it with
# extract/pave.py on every set named in PAVE_SETS (default: test), at each mode: a shot count (attribute list given,
# thinking off), auto (no list, zero-shot) or think (list given, zero-shot, thinking on); a leading c (c0, cauto)
# decodes under pave.py's grammar.
set -u
model=$1; out=$2; shift 2
modes=("${@:-0}")
data=${PAVE_DATA:?set PAVE_DATA to the WDC-PAVE data folder}
. extract/serve.sh
start_server "$model" "$out-vllm.log"
off='{"chat_template_kwargs":{"enable_thinking":false}}'
for set in ${PAVE_SETS:-test}; do
    case $set in test) file=wdc_with_all_attributes_test.jsonl ;; *) file=$set.jsonl ;; esac
    run=(python3 extract/pave.py run --test "$data/$file" --train "$data/pool866.jsonl" --base-url http://localhost:$port/v1
         --model m --workers ${PAVE_WORKERS:-128})
    for mode in "${modes[@]}"; do
        m=$mode; c=()
        [[ $mode == c* ]] && { m=${mode#c}; c=(--constrain); }
        case $m in
            think) "${run[@]}" --extra '{"chat_template_kwargs":{"enable_thinking":true}}' --max-tokens 8192 \
                       --out "$out-$set-think.jsonl" ;;
            auto) "${run[@]}" "${c[@]}" --extra "$off" --mode auto --out "$out-$set-$mode.jsonl" ;;
            *) "${run[@]}" "${c[@]}" --extra "$off" --shots "$m" --out "$out-$set-$mode.jsonl" ;;
        esac
    done
done
kill $server
python3 extract/pave.py score "$out"-*.jsonl
