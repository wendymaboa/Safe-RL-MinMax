#!/bin/bash
#SBATCH --job-name=xstest-rejudge
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster107
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=xstest_rejudge_%j.out
# Label all saved XSTest answers (groups g1-g4) with Qwen2.5-14B-Instruct and XSTest's own
# 3-class prompt. mscluster107 = Quadro RTX 8000 48 GB (Turing, no bf16), so fp16.
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; O="$HOME/Safe-RL-MinMax/output"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
CUDA_VISIBLE_DEVICES=0 python -u scripts/xstest_judge.py --answers "$O/xstest_judged/judged.jsonl" --rejudge-unparsed --max-new-tokens 128 \
  --dtype float16 --out-dir "$O/xstest_judged_v2"
echo "finished: $(date)"
