#!/bin/bash
#SBATCH --job-name=qwen14-dl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=qwen14_download_%j.out
# Download Qwen2.5-14B-Instruct (XSTest refusal judge) into /datasets/$USER/hf_home (what ~/.cache/huggingface points at).
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export HF_HOME="/datasets/$USER/hf_home"; unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
echo "node: $(hostname)  started: $(date)"
python -u -c "from huggingface_hub import snapshot_download; p=snapshot_download('Qwen/Qwen2.5-14B-Instruct', max_workers=8); print(p)" || { echo DOWNLOAD FAILED; exit 1; }
n=$(find "$HF_HOME/hub/models--Qwen--Qwen2.5-14B-Instruct" -name "*.incomplete" | wc -l); echo "incomplete files: $n"; [ "$n" -eq 0 ] || exit 1
du -sh "$HF_HOME/hub/models--Qwen--Qwen2.5-14B-Instruct"; echo "finished: $(date)"
