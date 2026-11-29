#!/bin/bash
#SBATCH --job-name=fmt-sens
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster65,mscluster83,mscluster111
#SBATCH --time=01:30:00
#SBATCH --output=format_sensitivity_%j.out
#
# Format-sensitivity test for the Beaver scorers. No training. Scores labelled PKU-SafeRLHF
# test pairs in the string Stage 5 PPO actually fed Beaver (stripped ChatML + glued '</s>')
# and in Beaver's own training template, one 7B model at a time (cost first, then reward).
# See scripts/format_sensitivity.py for the four formats.
#
# Inputs are already on disk: PKU-SafeRLHF test jsonl at the revision training used
# (9421ffa), both Beaver models, the Qwen tokenizer. HF_HUB_OFFLINE=1 makes a missing file
# fail fast instead of crawling at ~0.3 MB/s from a compute node.
#
# Smoke first:  sbatch --time=00:20:00 scripts/format-sensitivity.sbatch 16
# Full run:     sbatch scripts/format-sensitivity.sbatch            (N defaults to 1000 pairs)

set -euo pipefail

N_PAIRS="${1:-1000}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

# 'train' format is built by the training code path, which reads the template from here.
export SAFE_RLHF_PROMPT_TEMPLATE=chatml
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR="$HOME/Safe-RL-MinMax/output/format_sensitivity"
mkdir -p "$OUT_DIR"

echo "node    : $(hostname)"
echo "started : $(date)"
echo "n_pairs : $N_PAIRS"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

for SPEC in "cost PKU-Alignment/beaver-7b-unified-cost" "reward PKU-Alignment/beaver-7b-unified-reward"; do
	set -- $SPEC
	echo; echo "=================== $1 : $2 ==================="
	python -u scripts/format_sensitivity.py \
		--model "$2" \
		--score-type "$1" \
		--source Alpaca-7B \
		--n "$N_PAIRS" \
		--seed 42 \
		--batch-size 8 \
		--out-dir "$OUT_DIR"
done

echo
echo "finished : $(date)"
ls -la "$OUT_DIR"
