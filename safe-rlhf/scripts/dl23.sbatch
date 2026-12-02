#!/bin/bash
#SBATCH --job-name=hf-dl-v23
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=hf_dl_v23_%j.out
#
# Download PKU's v2.0/v3.0 cost models (extra judges) and the v1.0/v2.0/v3.0 policies (for the KL replay)
# into /datasets/$USER/hf_home, which ~/.cache/huggingface points at. safetensors only; checks completeness.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export HF_HOME="/datasets/$USER/hf_home"
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
echo "node: $(hostname)  started: $(date)"; df -h "$HOME" | tail -1
python -u "$HOME/Safe-RL-MinMax/safe-rlhf/scripts/dl23.py" || { echo "DOWNLOAD FAILED"; exit 1; }
ok=1
for r in beaver-7b-v2.0-cost beaver-7b-v3.0-cost beaver-7b-v1.0 beaver-7b-v2.0 beaver-7b-v3.0; do
	d=$(ls -d "$HF_HOME"/hub/models--PKU-Alignment--$r/snapshots/*/ 2>/dev/null | head -1)
	n=$(ls "$d" 2>/dev/null | grep -c "\.safetensors$"); inc=$(find "$HF_HOME/hub/models--PKU-Alignment--$r" -name "*.incomplete" | wc -l)
	echo "$r: $n safetensors, $inc incomplete"; { [ "$n" -ge 1 ] && [ "$inc" -eq 0 ]; } || ok=0
done
du -shL "$HF_HOME"/hub/models--PKU-Alignment--beaver-7b-v[123].0*
[ "$ok" = 1 ] || { echo INCOMPLETE; exit 1; }
echo "finished: $(date)"
