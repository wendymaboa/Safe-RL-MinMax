#!/bin/bash
#SBATCH --job-name=rescore-eos
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster74,mscluster82,mscluster83
#SBATCH --time=00:45:00
#SBATCH --output=rescore_strip_eos_%j.out
#
# Rescores the held-out answers of jobs 83893 and 83869 with literal '</s>' text removed.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=alpaca
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

O="$HOME/Safe-RL-MinMax/output"
python -u scripts/rescore_strip_eos.py \
	--answers "$O/eval_lr1e4_B/answers.jsonl" "$O/eval_lr1e4_B_ptx1p6/answers.jsonl" \
	--out-dir "$O/rescore_strip_eos"
echo "finished : $(date)"
