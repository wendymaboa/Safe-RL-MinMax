#!/bin/bash
#SBATCH --job-name=eval-beaver
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster110
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=eval_beaver_%j.out
# PKU's Beaver v1-v3 on the same 200 held-out prompts, on the same GPU type (Blackwell) as our
# bw evals, with the Alpaca control in the job (it should reproduce 54.5% unsafe).
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u scripts/eval_policies.py --policies PKU-Alignment/alpaca-7b-reproduced PKU-Alignment/beaver-7b-v1.0 \
  PKU-Alignment/beaver-7b-v2.0 PKU-Alignment/beaver-7b-v3.0 --source Alpaca-7B --n-prompts 200 --seed 42 \
  --dtype bfloat16 --out-dir "$HOME/Safe-RL-MinMax/output/eval_bw_beaver"
echo "finished: $(date)"
