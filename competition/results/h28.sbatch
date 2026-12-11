#!/bin/bash
#SBATCH --partition=gpu-medium
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
# The kit's own run (compare.py run) of inkling2-mini-sft-lora-1gpu on one H200: the base bbf58212 against the
# checkout in runs/h28/repo (450302bb), run.command's 14 HALO_ switches set for both sides. Every folder the kit
# writes or reads is mounted at a neutral path (/workspace, /scratch/*), so no host path reaches the results.
module load apptainer/1.1.9
set -uo pipefail
: "${HPC_ROOT:?set HPC_ROOT to the shared folder}"
IMAGE="$HPC_ROOT/images/halo-hopper-1.3.0.sif"
R="$HPC_ROOT/runs/h28"
SCRATCH="/tmp/$USER-$SLURM_JOB_ID"
mkdir -p "$SCRATCH/home"
echo "job $SLURM_JOB_ID, GPU $CUDA_VISIBLE_DEVICES, points ${1:-all}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,temperature.gpu --format=csv
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    -i "$CUDA_VISIBLE_DEVICES" -l 5 > "$R/driver/gpu-$SLURM_JOB_ID.csv" &
trap 'kill %1 2>/dev/null; rm -rf "$SCRATCH"' EXIT
cat > "$SCRATCH/env" <<ENV
HF_HOME=/scratch/hf
TMPDIR=/scratch/tmp
HALO_DATA_ROOT=/scratch/data
TRITON_CACHE_DIR=/scratch/tmp/triton
XDG_CACHE_HOME=/scratch/tmp/cache
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYTHONDONTWRITEBYTECODE=1
HF_HUB_OFFLINE=1
HALO_INKLING2_COMPILE=1
HALO_GRADIENT_CHECKPOINTING_PLAN=auto
HALO_CUDA_GRAPH_BODY=1
HALO_GROUPED_MM_TRITON=1
HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION=0.97
HALO_RELATIVE_LOGIT_FLASH_FORWARD=1
HALO_INKLING2_FUSED_LAYERS=1
HALO_INKLING2_FUSED_NORMS=1
HALO_INKLING2_SWIGLU_KERNEL=1
HALO_INKLING2_MESSAGE_RECOMPUTE=1
HALO_INKLING2_RELATIVE_LOGIT_RECOMPUTE=1
HALO_INKLING2_SWIGLU_ROUTING_GRADIENT=1
HALO_TRAIN_MODE_CACHE=1
HALO_INKLING2_SKIP_UNREAD_EXPERT_OUTPUT=1
ENV
POINTS=${1:+--points $1}
apptainer exec --nv --cleanenv --home "$SCRATCH/home:/scratch/home" --bind "$R/repo:/workspace" \
    --bind "$R/root:/scratch/reference" --bind "$HPC_ROOT/hf:/scratch/hf" --bind "$HPC_ROOT/data:/scratch/data" \
    --bind "$SCRATCH:/scratch/tmp" --env-file "$SCRATCH/env" --pwd /workspace "$IMAGE" bash -c "
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
    --base bbf5821241d16218737b36fe9dba915892a99ee0 --root /scratch/reference $POINTS
echo \"run exit \$?\"
python scripts/benchmarks/reference/compare.py report /scratch/reference/results/inkling2-mini-sft-lora-1gpu
echo \"report exit \$?\""
echo "done"
