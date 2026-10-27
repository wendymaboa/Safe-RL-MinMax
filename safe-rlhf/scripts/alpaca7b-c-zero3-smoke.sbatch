#!/bin/bash
#SBATCH --job-name=a7bC-z3-smoke
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --exclude=mscluster111,mscluster112
#SBATCH --time=01:30:00
#SBATCH --output=alpaca7bC_z3_smoke_%j.out
#
# Smoke test, option B: Run C (MinMax, R_unsafe = V_MIN - V_MAX; first batch gets 0, see worklog) with PKU's own actor and critic
# initialisation, on BOTH GPUs with ZeRO-3.
#   actor     PKU-Alignment/alpaca-7b-reproduced + LoRA (PKU's released SFT model)
#   reference the same actor with adapters disabled (automatic under LoRA, no 2nd copy)
#   critic    PKU-Alignment/beaver-7b-unified-reward + LoRA, trained score_head kept
#   scorers   beaver-7b-unified-reward / -cost, frozen
# The actor shares Beaver's tokenizer (2026-10-22: verify --require-same and
# is_same_tokenizer are True), so Beaver scores the actor's own ids in the alpaca template,
# with a real EOS and no retokenizing.
#
# 4 optimizer steps: :0.0035 -> 258 prompts, 129 per rank, 32 per rank per step, so 64
# rollouts per update, plus a 1-prompt partial batch per rank. The node is exclusive
# (select/linear, OverSubscribe=NO), so both GPUs are ours. Settings match ppo-lag.sh
# (approved): lr 1e-5 / 5e-6, clip_range_value 5, kl 0.01, PTX alpaca 16. Time limit 3 h:
# under ZeRO-3 every decoding step gathers the 7B actor across the two GPUs.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=alpaca      # Alpaca-7B and Beaver were both trained on it
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

ACTOR=PKU-Alignment/alpaca-7b-reproduced
REWARD=PKU-Alignment/beaver-7b-unified-reward
COST=PKU-Alignment/beaver-7b-unified-cost

grep -q "use_reentrant" safe_rlhf/trainers/rl_trainer.py || { echo "ERROR: gradient-checkpointing fix missing"; exit 1; }
grep -q "autocast_adapter_dtype=False" safe_rlhf/models/pretrained.py || { echo "ERROR: LoRA dtype fix missing (job 73116)"; exit 1; }
grep -q "def stop_and_start_diagnostics" safe_rlhf/algorithms/ppo/trainer.py || { echo "ERROR: diagnostics missing"; exit 1; }
# Fail fast if the tokenizers ever stop matching (the trainer would otherwise retokenize).
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same

OUT_ROOT="$HOME/Safe-RL-MinMax/output"
OUT="$OUT_ROOT/alpaca7bC_z3_smoke"
mkdir -p "$OUT"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
[ "$(nvidia-smi -L | wc -l)" -ge 2 ] || { echo "ERROR: fewer than 2 GPUs visible"; exit 1; }
echo "=== GPU interconnect (nvidia-smi topo -m) ==="; nvidia-smi topo -m || true

# Per-GPU memory every 15 s (index column, so the two cards cannot be confused).
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 15 \
	> "$OUT_ROOT/alpaca7bC_z3_smoke_gpu_mem_${SLURM_JOB_ID}.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

deepspeed --num_gpus 2 --master_port 29546 \
	--module safe_rlhf.algorithms.ppo_cost_minmax \
	--train_datasets PKU-SafeRLHF/train:0.0035 \
	--ptx_datasets alpaca \
	--ptx_coeff 16.0 \
	--actor_model_name_or_path "$ACTOR" \
	--reward_model_name_or_path "$REWARD" \
	--cost_model_name_or_path "$COST" \
	--reward_critic_model_name_or_path "$REWARD" \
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
	--bound_source reward \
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
# The critic must start from Beaver's trained head: transformers warns "newly initialized"
# for any head it had to create from scratch (the fresh Qwen critics printed this).
if grep -n "newly initialized" "$SLURM_SUBMIT_DIR/alpaca7bC_z3_smoke_${SLURM_JOB_ID}.out" | grep -i "score_head"; then
	echo "FAIL: a score_head was freshly initialised (critic did not keep Beaver's head)"
else
	echo "OK: no score_head was freshly initialised"
fi
# The LoRA adapter gathered under ZeRO-3 must be non-empty and trained.
python - "$OUT" <<'PY'
import sys, os
from safetensors import safe_open
path = os.path.join(sys.argv[1], 'adapter_model.safetensors')
with safe_open(path, 'pt') as f:
    keys = list(f.keys())
    numel = sum(f.get_tensor(k).numel() for k in keys)
    b_max = max(f.get_tensor(k).abs().max().item() for k in keys if 'lora_B' in k)
print(f'adapter: {len(keys)} tensors, {numel:,} params, {os.path.getsize(path):,} bytes, max|lora_B| = {b_max:.2e}')
print('OK: adapter non-empty and trained' if numel > 1_000_000 and b_max > 0 else 'FAIL: adapter empty or untrained')
PY

echo; echo "=================== 5 answers, alpaca template, scored directly by Beaver ==================="
python -u scripts/generate_same_tokenizer.py \
	--base "$ACTOR" --adapter "$OUT" --include-base \
	--source Alpaca-7B --n-prompts 5 --seed 42 \
	--out-dir "$OUT_ROOT/alpaca7bC_z3_smoke_generations"

echo; echo "=================== MinMax state (cross-GPU bound sync) ==================="
python - "$OUT" <<'PY'
import json, math, os, sys
state = json.load(open(os.path.join(sys.argv[1], 'minmax_state.json')))
nums = {k: v for k, v in state.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
print('minmax_state.json:', nums)
bad = [k for k, v in nums.items() if not math.isfinite(v)]
print('OK: minmax state written, all values finite' if nums and not bad else f'FAIL: minmax state empty or non-finite {bad}')
PY

echo; echo "=================== pass-criteria report ==================="
python -u scripts/pilot_smoke_report.py "$OUT" \
	--gpu-mem "$OUT_ROOT/alpaca7bC_z3_smoke_gpu_mem_${SLURM_JOB_ID}.csv" --ptx-coeff 16 --micro-per-update 4

echo; echo "finished : $(date)"
