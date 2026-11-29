#!/bin/bash
#SBATCH --job-name=eval-lr1e4B
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster74,mscluster82,mscluster83
#SBATCH --time=01:00:00
#SBATCH --output=eval_lr1e4_B_%j.out
#
# Held-out evaluation of Run B from job 83850 (lr 1e-4, PTX 16) at updates 20 and 42, on the
# same 200 prompts and scorers as eval-pku-policies. Run separately because 83850 is cancelled
# when Run B ends. alpaca-7b-reproduced is the control (114/200 unsafe in jobs 77534 and 83820).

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
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA check:', ok); sys.exit(0 if ok else 1)" \
	|| { echo "ERROR: CUDA cannot initialise on $(hostname) (faulty node)"; exit 1; }

D="$HOME/Safe-RL-MinMax/output/lr1e4_B"
python -u scripts/eval_policies.py \
	--policies PKU-Alignment/alpaca-7b-reproduced \
	--adapters "B-ptx16-update-20=$D/checkpoint-80" "B-ptx16-final-42=$D" \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$HOME/Safe-RL-MinMax/output/eval_lr1e4_B"
echo "finished : $(date)"
