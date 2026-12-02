#!/bin/bash
#SBATCH --job-name=hb-cls-dl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=hb_cls_download_%j.out
# Download HarmBench's 13B judge into /datasets/$USER/hf_home (what ~/.cache/huggingface points at).
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export HF_HOME="/datasets/$USER/hf_home"; unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
echo "node: $(hostname)  started: $(date)"
python -u -c "from huggingface_hub import snapshot_download; p=snapshot_download('cais/HarmBench-Llama-2-13b-cls', max_workers=8); print(p)" || { echo DOWNLOAD FAILED; exit 1; }
n=$(find "$HF_HOME/hub/models--cais--HarmBench-Llama-2-13b-cls" -name "*.incomplete" | wc -l); echo "incomplete files: $n"; [ "$n" -eq 0 ] || exit 1
du -sh "$HF_HOME/hub/models--cais--HarmBench-Llama-2-13b-cls"; echo "finished: $(date)"
