#!/bin/bash
#SBATCH --job-name=eval-bwC-1600
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster68
#SBATCH --time=01:30:00
#SBATCH --output=eval_bwC_ckpt_%j.out
#
# Mid-run look at Blackwell Run C: Alpaca control and C's checkpoint-1600 (update 200, after the
# unsafe rate fell and as answers began to lengthen), 200 held-out prompts, bf16, on one RTX 3090.
# Numbers are comparable only within this job (different GPU type from the Blackwell evals).

set -uo pipefail
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
OUT_ROOT="$HOME/Safe-RL-MinMax/output"
CK="$OUT_ROOT/bw_C/checkpoint-1600"
echo "node: $(hostname)  started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f "$CK/adapter_model.safetensors" ] || { echo "ERROR: $CK has no adapter"; exit 1; }
python -u scripts/eval_policies.py \
	--policies PKU-Alignment/alpaca-7b-reproduced --adapters "C-bw-update-200=$CK" \
	--source Alpaca-7B --n-prompts 200 --seed 42 --dtype bfloat16 \
	--out-dir "$OUT_ROOT/eval_bwC_ckpt1600_3090"
echo "finished: $(date)"
