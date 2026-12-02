#!/bin/bash
#SBATCH --job-name=judge23-kl
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster68,mscluster82
#SBATCH --time=10:00:00
#SBATCH --output=judge23_kl_%j.out
#
# (1) Re-score every saved held-out answer (B, C, C2, PPO-Lag, the prefix arms and PKU's v1/v2/v3 policies)
#     with beaver-7b-v2.0-cost and v3.0-cost. NOTE: summary.json keys say unsafe_v1/cost_v1 whatever the judge.
# (2) KL replay: sequence-sum of log pi - log pi_ref on each policy's own saved answers.
set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
EV=("$O"/eval_bw_B "$O"/eval_bw_C "$O"/eval_bw_C2 "$O"/eval_bw_PPOLag "$O"/eval_bw_Cprefix "$O"/eval_bw_Bprefix "$O"/eval_pku_policies)
for v in 2 3; do
	python -u scripts/rescore_answers.py --evals "${EV[@]}" --judge PKU-Alignment/beaver-7b-v$v.0-cost --out-dir "$O/rescore_v${v}cost" || echo "rescore v$v FAILED"
done
python -u scripts/kl_replay.py --evals "${EV[@]}" --out-dir "$O/kl_replay" || echo "kl replay FAILED"
echo "finished: $(date)"
