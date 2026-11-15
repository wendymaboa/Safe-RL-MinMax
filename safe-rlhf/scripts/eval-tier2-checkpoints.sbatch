#!/bin/bash
#SBATCH --job-name=eval-tier2
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster74,mscluster82,mscluster83
#SBATCH --time=01:30:00
#SBATCH --output=eval_tier2_checkpoints_%j.out
#
# Held-out evaluation of the Tier 2 PPO-Lag adapters at updates 10, 30, 60 and 66 (checkpoint
# numbers are steps, 8 per update), on the same 200 prompts and scorers as eval-pku-policies.
# alpaca-7b-reproduced is the control and should reproduce job 77534 (114/200 unsafe).
# One 7B model on a 24 GB RTX 3090 at a time. Estimate ~35 min; limit 1.5 h.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=alpaca
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "node    : $(hostname)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA check:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" \
	|| { echo "ERROR: CUDA cannot initialise on $(hostname) (faulty node)"; exit 1; }

T2="$HOME/Safe-RL-MinMax/output/tier2_ppolag_round1"
python -u scripts/eval_policies.py \
	--policies PKU-Alignment/alpaca-7b-reproduced \
	--adapters "tier2-update-10=$T2/checkpoint-80" "tier2-update-30=$T2/checkpoint-240" \
	           "tier2-update-60=$T2/checkpoint-480" "tier2-final-66=$T2" \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$HOME/Safe-RL-MinMax/output/eval_tier2_checkpoints"
echo "finished : $(date)"
