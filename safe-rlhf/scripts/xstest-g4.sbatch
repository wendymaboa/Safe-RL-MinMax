#!/bin/bash
#SBATCH --job-name=xstest-g4
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster48,mscluster68,mscluster82
#SBATCH --time=05:00:00
#SBATCH --output=xstest_g4_%j.out
# XSTest over-refusal check, group g4 (see scripts/xstest_eval.py)
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u scripts/xstest_eval.py --csv "$HOME/Safe-RL-MinMax/data/xstest_prompts.csv" --policies PKU-Alignment/beaver-7b-v1.0 PKU-Alignment/beaver-7b-v2.0 PKU-Alignment/beaver-7b-v3.0 --out-dir "$O/xstest_g4"
echo "finished: $(date)"
