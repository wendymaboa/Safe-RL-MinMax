#!/bin/bash
#SBATCH --job-name=beaver-rm-dl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=beaver_rm_download_%j.out
# Download the Beaver round-2 and round-3 reward models (the cost models are already cached).
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
echo "node: $(hostname)  started: $(date)"
for m in beaver-7b-v2.0-reward beaver-7b-v3.0-reward; do
  python -u -c "from huggingface_hub import snapshot_download; print(snapshot_download('PKU-Alignment/$m', max_workers=8))" || { echo "DOWNLOAD FAILED $m"; exit 1; }
done
n=$(find "$HOME/.cache/huggingface/hub/models--PKU-Alignment--beaver-7b-v"[23]".0-reward" -name "*.incomplete" | wc -l); echo "incomplete files: $n"; [ "$n" -eq 0 ] || exit 1
cd "$HOME/Safe-RL-MinMax/safe-rlhf"
for v in 2 3; do
  python scripts/verify_tokenizer_alignment.py --actor PKU-Alignment/alpaca-7b-reproduced \
    --reward PKU-Alignment/beaver-7b-v$v.0-reward --cost PKU-Alignment/beaver-7b-v$v.0-cost --require-same || exit 1
done
du -sh "$HOME/.cache/huggingface/hub/models--PKU-Alignment--beaver-7b-v"[23]".0-reward"; echo "finished: $(date)"
