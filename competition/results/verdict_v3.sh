#!/bin/bash
# The kit's run of the whole row into one --out, /vol/results/verdict-v3, split by length: each job runs POINTS
# (one length's batch-1 and largest-batch points, its search included), and a last job with POINTS=all reads every
# launch back and writes the row's result. Modal sets NVIDIA_VISIBLE_DEVICES to the container's GPU UUID, which the
# kit holds in each launch's identity; CUDA does not read it inside the container, so every job sets the same value
# and a launch from one container is read back in another.
export NVIDIA_VISIBLE_DEVICES=all
OUT=/vol/results/verdict-v3
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv,noheader
mkdir -p /tmp/work && cd /tmp/work && rm -rf head && git clone -q /vol/bundles/b300v3.bundle head && cd head \
  && git checkout -q b300-v3 && git log --oneline -1 && git status --short | head -3
export HALO_INKLING2_COMPILE=1 HALO_GRADIENT_CHECKPOINTING_PLAN=auto HALO_CUDA_GRAPH_BODY=1 \
  HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION=0.97 HALO_INKLING2_FUSED_LAYERS=1 HALO_INKLING2_FUSED_NORMS=1 \
  HALO_INKLING2_SWIGLU_KERNEL=1 HALO_INKLING2_MESSAGE_RECOMPUTE=1 HALO_INKLING2_RELATIVE_LOGIT_RECOMPUTE=1 \
  HALO_INKLING2_SWIGLU_ROUTING_GRADIENT=1 HALO_TRAIN_MODE_CACHE=1 HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT=1 \
  HALO_FROZEN_EXPERTS_FP8=1 HALO_RELATIVE_LOGIT_FLASH_BACKWARD=1 HALO_INKLING2_ROUTER_KERNEL=1 \
  HALO_LORA_FOLDED_SCALING=1 HALO_LORA_FOLDED_SUMS=1 HALO_INKLING2_RESIDUAL_SPLIT_GRADIENTS=1 \
  HALO_MOE_ROUTE_SORT_SMALL_BLOCKS=1 HALO_FROZEN_EXPERTS_FP8_PACKED_OPERANDS=1 HALO_RELATIVE_LOGIT_UNFILLED_GRADIENT=1 \
  HALO_RELATIVE_LOGIT_FAR_KEYS_IN_GRAPHS=1
env | grep -E '^HALO_' | sort | tr '\n' ' '; echo
python -c "import sys,json,hashlib; sys.path.insert(0,'scripts/benchmarks/reference'); import provenance as p; \
s=p.directory_stats(p.interpreter_directories()); print('INTERP', len(s), hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:16])"
python -c "import os,json,hashlib,sys; sys.path.insert(0,'scripts/benchmarks/reference'); import launching as l; \
e=l.launch_identity_env(os.environ); print('IDENV', len(e), hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()[:16])"
python -u scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base bbf5821241d16218737b36fe9dba915892a99ee0 --root /vol/reference --points "$POINTS" --repeats 3 \
  --out "$OUT" 2>&1 | grep --line-buffered -vE "FutureWarning|warnings.warn|AddedToken|special_tokens|it/s\]" \
  | sed -u -E 's/,"kit":\{[^}]*\}//'
echo "run exit ${PIPESTATUS[0]}"
if [ "$POINTS" = all ]; then
  python scripts/benchmarks/reference/compare.py report "$OUT" > "$OUT/report.txt" 2>&1
  echo "report exit $?"
  cat "$OUT/report.txt"
fi
