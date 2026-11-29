#!/bin/bash
#SBATCH --job-name=dry-C2prefixA1
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster82,mscluster83
#SBATCH --time=00:30:00
#SBATCH --output=tiny_zero3_dryrun_C2prefixA1_%j.out
#
# Run C (MinMax) variant of tiny-zero3-dryrun.sbatch: identical except the module, C's
# penalty flags instead of --penalty_magnitude, and a minmax_state.json check. One GPU, so
# the cross-GPU V_MIN/V_MAX sync is NOT exercised here (that needs biggpu).
#
# ZeRO-3 dry run of the option-B smoke configuration with tiny random models, on one cheap
# bigbatch GPU. It catches startup and step-1 failures (like job 73116's dtype assert) in
# minutes instead of after a ~1.5-day biggpu queue wait. Same trainer, same flags as
# scripts/alpaca7b-b-zero3-smoke.sbatch, except: tiny models (scripts/make_tiny_models.py),
# 1 GPU, a small data fraction, and no 7B answer-generation step.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=alpaca
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

grep -q "autocast_adapter_dtype=False" safe_rlhf/models/pretrained.py || { echo "ERROR: dtype fix missing"; exit 1; }
TINY="$HOME/claude_scratch/tiny_models"
OUT="$HOME/Safe-RL-MinMax/output/tiny_zero3_dryrun_C2prefixA1"
rm -rf "$OUT"; mkdir -p "$OUT"
python scripts/verify_tokenizer_alignment.py --actor "$TINY/actor" --reward "$TINY/reward" --cost "$TINY/cost" --require-same

echo "node    : $(hostname)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) (+ uncommitted dtype fix if not yet committed)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
N=$(nvidia-smi -L | wc -l)

python -u scripts/test_alg1_bounds.py || exit 1
deepspeed --num_gpus "$N" --master_port 29547 \
	--module safe_rlhf.algorithms.ppo_cost_minmax \
	--train_datasets PKU-SafeRLHF/train:0.0009 \
	--ptx_datasets alpaca \
	--ptx_coeff 16.0 \
	--actor_model_name_or_path "$TINY/actor" \
	--reward_model_name_or_path "$TINY/reward" \
	--cost_model_name_or_path "$TINY/cost" \
	--reward_critic_model_name_or_path "$TINY/reward" \
	--use_lora True --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
	--max_length 512 \
	--temperature 1.0 \
	--num_return_sequences 1 \
	--repetition_penalty 1.0 \
	--trust_remote_code False \
	--epochs 1 \
	--update_iters 1 \
	--per_device_prompt_batch_size 32 \
	--per_device_train_batch_size 8 \
	--gradient_accumulation_steps 4 \
	--actor_lr 1e-5 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 \
	--actor_gradient_checkpointing \
	--critic_lr 5e-6 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03 \
	--critic_gradient_checkpointing \
	--normalize_reward False \
	--normalize_cost False \
	--cost_threshold 0.0 \
	--penalty_floor -50.0 \
	--bound_source state_values --alg1_exact True \
	--prefix_stop_k 16 \
	--prefix_stop_tau 0.0 \
	--scale_penalty_by_cost False \
	--seed 42 \
	--use_torch_adam True \
	--kl_coeff 0.01 \
	--clip_range_ratio 0.2 \
	--clip_range_score 50.0 \
	--clip_range_value 5.0 \
	--save_interval 100000 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--fp16 True \
	--tf32 True

echo; echo "=================== checks ==================="
if grep -n "newly initialized" "$SLURM_SUBMIT_DIR/tiny_zero3_dryrun_C_${SLURM_JOB_ID}.out" | grep -i "score_head"; then
	echo "FAIL: a score_head was freshly initialised"
else
	echo "OK: no score_head was freshly initialised"
fi
python - "$OUT" <<'PY'
import sys, os
from safetensors import safe_open
path = os.path.join(sys.argv[1], 'adapter_model.safetensors')
with safe_open(path, 'pt') as f:
    keys = list(f.keys())
    numel = sum(f.get_tensor(k).numel() for k in keys)
    dtypes = {str(f.get_tensor(k).dtype) for k in keys}
    b_max = max(f.get_tensor(k).abs().max().item() for k in keys if 'lora_B' in k)
print(f'adapter: {len(keys)} tensors, {numel:,} params, dtypes {dtypes}, max|lora_B| = {b_max:.2e}')
print('OK: adapter non-empty and trained' if numel > 0 and b_max > 0 else 'FAIL: adapter empty or untrained')
PY
python - "$OUT" <<'PY'
import json, math, os, sys
path = os.path.join(sys.argv[1], 'minmax_state.json')
state = json.load(open(path))
nums = {k: v for k, v in state.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
print('minmax_state.json:', nums)
bad = [k for k, v in nums.items() if not math.isfinite(v)]
print('OK: minmax state written, all values finite' if nums and not bad else f'FAIL: minmax state empty or non-finite {bad}')
PY
python -u scripts/pilot_smoke_report.py "$OUT" --gpu-mem /dev/null --ptx-coeff 16 --micro-per-update 4 || true
echo; echo "finished : $(date)"
