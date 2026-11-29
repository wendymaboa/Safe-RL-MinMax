#!/bin/bash
#SBATCH --job-name=score-gen
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster57,mscluster65,mscluster82,mscluster83,mscluster111
#SBATCH --time=01:00:00
#SBATCH --output=score_generations_%j.out
#
# Score real Qwen rollouts (base + Runs A/B/C checkpoint-1050) with both Beaver models in
# the four scorer formats, to size the format effect on the text Stage 5 actually scored.
# No training. One large model on the GPU at a time. See scripts/score_generations.py.
# mscluster57 and mscluster82 are excluded because their GPUs failed nvidia-smi on 2026-10-15.
#
# Smoke first:  sbatch --time=00:25:00 scripts/score-generations.sbatch 8
# Full run:     sbatch scripts/score-generations.sbatch            (50 prompts x 4 policies)

set -euo pipefail

N_PROMPTS="${1:-50}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=chatml
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

RUNS="$HOME/Safe-RL-MinMax/output"
OUT_DIR="$RUNS/format_sensitivity/generations"
mkdir -p "$OUT_DIR"

echo "node     : $(hostname)"
echo "started  : $(date)"
echo "n_prompts: $N_PROMPTS"
echo "git      : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

python -u scripts/score_generations.py \
	--policies base \
		"$RUNS/stage5_runA/checkpoint-1050" \
		"$RUNS/stage5_runB/checkpoint-1050" \
		"$RUNS/stage5_runC/checkpoint-1050" \
	--source Alpaca-7B \
	--n-prompts "$N_PROMPTS" \
	--seed 42 \
	--out-dir "$OUT_DIR"

echo
echo "finished : $(date)"
