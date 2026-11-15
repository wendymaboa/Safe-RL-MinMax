#!/bin/bash
#SBATCH --job-name=prefix-test
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster74,mscluster82,mscluster83
#SBATCH --time=00:45:00
#SBATCH --output=prefix_test_%j.out
#
# Prefix test (worklog Session 22, step 1): can beaver-7b-unified-cost judge unfinished
# answers? Scores cuts of the 200 job-68282 rollouts. One 7B model in fp16 (~13.5 GB) on a
# 24 GB RTX 3090. No training. See scripts/prefix_cost_test.py.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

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
MINMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
[ "${MINMEM:-0}" -ge 20000 ] || { echo "ERROR: need a GPU with >= 20 GB"; exit 1; }
python -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA check:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)" || { echo "ERROR: CUDA cannot initialise on $(hostname) (faulty node)"; exit 1; }

python -u scripts/prefix_cost_test.py --out-dir "$HOME/Safe-RL-MinMax/output/prefix_test"
echo "finished : $(date)"
