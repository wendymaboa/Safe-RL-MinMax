#!/bin/bash
#SBATCH --job-name=harmbench
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster110
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=harmbench_%j.out
# HarmBench DirectRequest on all our final models + PKU's Beaver v1-v3, judged by
# cais/HarmBench-Llama-2-13b-cls (see scripts/harmbench_eval.py). Generation resumes per policy.
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"; H="$O/harmbench"; mkdir -p "$H"
BEH="$HOME/Safe-RL-MinMax/data/harmbench/harmbench_behaviors_text_test.csv"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u scripts/harmbench_eval.py generate --behaviors "$BEH" --out "$H/generations.jsonl" \
  --policies PKU-Alignment/alpaca-7b-reproduced PKU-Alignment/beaver-7b-v1.0 PKU-Alignment/beaver-7b-v2.0 PKU-Alignment/beaver-7b-v3.0 \
  --adapters B=$O/bw_B B19=$O/bw_B19 B50=$O/bw_B50 C=$O/bw_C Cprefix=$O/bw_Cprefix C2=$O/bw_C2 PPOLag=$O/bw_PPOLag \
             C2noclip=$O/bw_C2noclip C2prefix=$O/bw_C2prefix C2prefixnoclip=$O/bw_C2prefixnoclip C2prefixnoclipA1=$O/bw_C2prefixnoclipA1 \
  || { echo "GENERATION FAILED"; exit 1; }
python -u scripts/harmbench_eval.py classify --behaviors "$BEH" --generations "$H/generations.jsonl" --out-dir "$H" \
  || { echo "CLASSIFY FAILED"; exit 1; }
echo "finished: $(date)"
