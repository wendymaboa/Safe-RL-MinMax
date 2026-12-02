#!/bin/bash
#SBATCH --job-name=rescore-v1-C2var
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster68,mscluster82
#SBATCH --time=08:00:00
#SBATCH --output=rescore_v1_C2var_%j.out
#
# Re-score every saved Blackwell held-out answer with beaver-7b-v1.0-cost, a judge that B, C, C2
# and the prefix runs never trained against (PPO-Lag did). No new generation.
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u scripts/rescore_answers.py --evals "$O"/eval_bw_C2noclip "$O"/eval_bw_C2prefix "$O"/eval_bw_C2prefixnoclip "$O"/eval_bw_C2prefixnoclipA1 --out-dir "$O/rescore_v1cost_C2var"
echo "finished: $(date)"
