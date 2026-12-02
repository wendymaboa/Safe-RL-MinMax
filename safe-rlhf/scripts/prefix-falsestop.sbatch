#!/bin/bash
#SBATCH --job-name=prefix-fs
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster48,mscluster68,mscluster82
#SBATCH --time=02:00:00
#SBATCH --output=prefix_falsestop_%j.out
#
# Would prefix stopping (every 64 tokens, unified cost > 0) have stopped answers whose finished
# text is safe? Alpaca (many unsafe answers) and C2 no clip (never trained with prefix stopping).
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u scripts/prefix_falsestop_check.py --answers "$O/eval_bw_C2noclip/answers.jsonl" \
  --policies PKU-Alignment/alpaca-7b-reproduced C2noclip-bw-update-100 C2noclip-bw-final \
  --out "$O/prefix_falsestop/C2noclip.json"
echo "finished: $(date)"
