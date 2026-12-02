#!/bin/bash
#SBATCH --job-name=gpu-probe
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=gpu_probe_%N_%j.out
#
# Read-only GPU probe: which nodes' GPUs work with our stack (safe-rlhf-cu128)? No models,
# no data, about 1-2 minutes. Submit one job per node, pinned with --nodelist; each appends
# its verdict to output/gpu_probe/summary.csv.
#
#   for n in mscluster110 mscluster111 mscluster112 mscluster106 mscluster107; do
#       sbatch --nodelist=$n scripts/gpu-probe.sbatch; done

set -uo pipefail          # no -e: a failing check must still be logged, not abort the probe
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"  # keep Triton autotune files off NFS

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
cd "$HOME/Safe-RL-MinMax/safe-rlhf"

echo "node    : $(hostname)"
echo "started : $(date)"
echo "== nvidia-smi"
nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv
N=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$N" -ge 2 ]; then echo "== topology"; nvidia-smi topo -m; fi

echo "== torch checks"
timeout 300 python -u scripts/gpu_probe.py --summary "$HOME/Safe-RL-MinMax/output/gpu_probe/summary.csv"
echo "probe exit=$?"

if [ "$N" -ge 2 ]; then              # multi-GPU nodes: can the GPUs talk (NCCL), as ZeRO-3 needs?
	echo "== NCCL all-reduce across $N GPUs"
	NCCL_PY="/tmp/${USER}_nccl_probe_${SLURM_JOB_ID}.py"
	cat > "$NCCL_PY" <<'PY'
import os, torch, torch.distributed as dist
dist.init_process_group('nccl')
r = dist.get_rank(); torch.cuda.set_device(r)
x = torch.ones(1 << 20, device='cuda') * (r + 1)
dist.all_reduce(x)
ok = abs(x[0].item() - sum(range(1, dist.get_world_size() + 1))) < 1e-6
if r == 0:
    print(f'NCCL all-reduce over {dist.get_world_size()} GPUs: {"OK" if ok else "WRONG RESULT"}')
dist.destroy_process_group()
PY
	timeout 120 python -m torch.distributed.run --nproc_per_node="$N" --master_port 29561 "$NCCL_PY"
	echo "nccl exit=$?"
	rm -f "$NCCL_PY"
fi
echo "finished : $(date)"
