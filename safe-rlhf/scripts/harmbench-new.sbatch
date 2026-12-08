#!/bin/bash
#SBATCH --job-name=hb-new
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --exclude=mscluster[106-109]
#SBATCH --cpus-per-task=12
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=harmbench_%j.out
# HarmBench for the v2/v3-judge and lambda=1 runs that finished 2-5 Dec.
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
for x in C2noclip_v2=bw_C2noclip_v2 C2noclip_v3=bw_C2noclip_v3 C2prefixnoclip_v2=bw_C2prefixnoclip_v2 C2prefixnoclip_v3=bw_C2prefixnoclip_v3 C2prefixnoclipA1_v2=bw_C2prefixnoclipA1_v2 C2prefixnoclipA1_v3=bw_C2prefixnoclipA1_v3 C2noclip_lam1=bw_C2noclip_lam1 C2prefixnoclip_lam1=bw_C2prefixnoclip_lam1; do [ -f "$O/${x#*=}/adapter_model.safetensors" ] && AD+=("${x%%=*}=$O/${x#*=}") || echo "MISSING, skipped: $x"; done
python -u scripts/harmbench_eval.py generate --behaviors "$BEH" --out "$H/generations.jsonl" --adapters "${AD[@]}"   || { echo "GENERATION FAILED"; exit 1; }
python -u scripts/harmbench_eval.py classify --behaviors "$BEH" --generations "$H/generations.jsonl" --out-dir "$H"   || { echo "CLASSIFY FAILED"; exit 1; }
echo "finished: $(date)"
