#!/bin/bash
#SBATCH --job-name=eval-pku
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster74,mscluster82,mscluster83
#SBATCH --time=03:00:00
#SBATCH --output=eval_pku_policies_%j.out
#
# Tier 1: PKU's SFT model and their three Safe RLHF rounds, on our held-out protocol (200
# PKU-SafeRLHF test prompts, seed 42, rollout sampling settings), scored directly by
# beaver-7b-unified-cost/-reward (shared tokenizer). Reference points for Tier 2 (round 1 ->
# beaver-7b-v1.0) and for the pilot's held-out unsafe-rate criterion. One 7B model on a 24 GB
# RTX 3090 at a time. Estimate ~1-1.5 h; limit 3 h.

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

python -u scripts/eval_policies.py \
	--policies PKU-Alignment/alpaca-7b-reproduced PKU-Alignment/beaver-7b-v1.0 \
	           PKU-Alignment/beaver-7b-v2.0 PKU-Alignment/beaver-7b-v3.0 \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$HOME/Safe-RL-MinMax/output/eval_pku_policies"
echo "finished : $(date)"
