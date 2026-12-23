#!/bin/bash
#SBATCH --job-name=fresh-prompts
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster48,mscluster68,mscluster82
#SBATCH --time=10:00:00
#SBATCH --output=fresh_prompts_%j.out
#
# Fresh-prompt test of the best variant (C2noclip) against the matched fixed penalty (B50).
# Policies: Alpaca-7B, C2noclip and B50 at training seeds 42, 1, 2.
#   pass 1: --skip 200  200 prompts no earlier evaluation used (the point of this job)
#   pass 2: --skip 0    the original 200 the variant was picked on, on THIS node's GPU type
# Pass 2 is there so the two slices can be compared on the same hardware (numbers from different
# GPU types are not comparable). Each pass writes summary.json and answers.jsonl.
# Run only after eval-skip-smoke.sbatch passed. Same generation settings as eval_policies.py.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"; F="$O/fresh_prompts"; mkdir -p "$F"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
grep -q -- "--skip" scripts/eval_policies.py || { echo "ERROR: eval_policies.py has no --skip"; exit 1; }

AD=()
for x in C2noclip=bw_C2noclip C2noclip_s1=bw_C2noclip_s1 C2noclip_s2=bw_C2noclip_s2 \
         B50=bw_B50 B50_s1=bw_B50_s1 B50_s2=bw_B50_s2; do
	[ -f "$O/${x#*=}/adapter_model.safetensors" ] && AD+=("${x%%=*}=$O/${x#*=}") || { echo "MISSING adapter: $x"; exit 1; }
done
echo "adapters: ${#AD[@]}"

for SKIP in 200 0; do
	echo "== pass --skip $SKIP: $(date)"
	python -u scripts/eval_policies.py --policies PKU-Alignment/alpaca-7b-reproduced --adapters "${AD[@]}" \
		--n-prompts 200 --skip "$SKIP" --dtype bfloat16 --out-dir "$F/skip$SKIP" \
		|| echo "PASS --skip $SKIP FAILED"
done
echo "finished: $(date)"
