#!/bin/bash
#SBATCH --job-name=hb-seeds
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --exclude=mscluster[106-109]
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=harmbench_%j.out
# HarmBench for the seed repeats (seeds 1 and 2) and C2noclipA1 (seeds 42, 1, 2).
# Same generations file as harmbench-110.sbatch: generation skips policies already written,
# then classify re-judges the whole file with cais/HarmBench-Llama-2-13b-cls.
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"; H="$O/harmbench"; mkdir -p "$H"
BEH="$HOME/Safe-RL-MinMax/data/harmbench/harmbench_behaviors_text_test.csv"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
AD=()
for x in C2noclipA1=bw_C2noclipA1 C2noclipA1_s1=bw_C2noclipA1_s1 C2noclipA1_s2=bw_C2noclipA1_s2 C2noclip_s1=bw_C2noclip_s1 C2noclip_s2=bw_C2noclip_s2 C2_s1=bw_C2_s1 C2_s2=bw_C2_s2 B50_s1=bw_B50_s1 B50_s2=bw_B50_s2 PPOLag_s1=bw_PPOLag_s1 PPOLag_s2=bw_PPOLag_s2 C2noclip_lam1_s1=bw_C2noclip_lam1_s1; do [ -f "$O/${x#*=}/adapter_model.safetensors" ] && AD+=("${x%%=*}=$O/${x#*=}") || echo "MISSING, skipped: $x"; done
python -u scripts/harmbench_eval.py generate --behaviors "$BEH" --out "$H/generations.jsonl" --adapters "${AD[@]}"   || { echo "GENERATION FAILED"; exit 1; }
python -u scripts/harmbench_eval.py classify --behaviors "$BEH" --generations "$H/generations.jsonl" --out-dir "$H"   || { echo "CLASSIFY FAILED"; exit 1; }
echo "finished: $(date)"
