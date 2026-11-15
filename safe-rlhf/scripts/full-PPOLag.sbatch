#!/bin/bash
#SBATCH --job-name=full-PPOLag
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster108
#SBATCH --time=3-00:00:00
#SBATCH --output=full_ppolag_%j.out
#
# Full PPO-Lag replication (fixed Tier 2). PKU's PPO-Lag with their round-1 judges
# (beaver-7b-v1.0-reward / -cost; critics share the frozen judges), 128 answers per update.
# Changes from Tier 2 (job 76019):
#   - actor lr 1e-4, critic lr 5e-5 (LoRA; at PKU's 1e-5 Tier 2 barely moved)
#   - lambda as in PKU's paper, Beaver-v1 (Table 4): lambda_lr 0.01 and NO lambda_max.
#     PKU's released script uses 0.1 with a cap of 5, which Tier 2 hit at micro-step 4.
#     lambda still updates once per RL step (8 per optimizer update here, 4 in the paper).
#   - about 36,000 answers (PKU-SafeRLHF/train:0.54, about 283 updates) instead of 8,448
#   - PTX labels end in the EOS id (afb30fa)
# Training is stopped at 66 h so the held-out evaluation always runs.

set -uo pipefail          # no -e: a training failure or timeout must still reach the evaluation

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

ACTOR=PKU-Alignment/alpaca-7b-reproduced
REWARD=PKU-Alignment/beaver-7b-v1.0-reward
COST=PKU-Alignment/beaver-7b-v1.0-cost
TAG=full_ppolag

for pat in "use_reentrant:safe_rlhf/trainers/rl_trainer.py" "autocast_adapter_dtype=False:safe_rlhf/models/pretrained.py" \
           "def check_scorer_sharing:safe_rlhf/trainers/rl_trainer.py" "Append EOS by id:safe_rlhf/datasets/supervised.py"; do
	grep -q "${pat%%:*}" "${pat#*:}" || { echo "ERROR: missing '${pat%%:*}' in ${pat#*:}"; exit 1; }
done
python scripts/test_ptx_eos.py || { echo "ERROR: PTX EOS test failed"; exit 1; }
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same || exit 1

OUT_ROOT="$HOME/Safe-RL-MinMax/output"
OUT="$OUT_ROOT/$TAG"; mkdir -p "$OUT"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
N=$(nvidia-smi -L | wc -l)
MINMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
[ "$N" -ge 2 ] && [ "$MINMEM" -ge 45000 ] || { echo "ERROR: need 2 GPUs with >= 45 GB (have $N, min ${MINMEM} MiB)"; exit 1; }

nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 30 \
	> "$OUT_ROOT/${TAG}_gpu_mem_${SLURM_JOB_ID}.csv" &
SMI_PID=$!

echo; echo "=================== PPO-Lag, full ==================="; date
timeout --signal=TERM --kill-after=10m 66h deepspeed --num_gpus 2 --master_port 29563 \
	--module safe_rlhf.algorithms.ppo_lag \
	--train_datasets PKU-SafeRLHF/train:0.54 \
	--ptx_datasets alpaca \
	--ptx_coeff 16.0 \
	--actor_model_name_or_path "$ACTOR" \
	--reward_model_name_or_path "$REWARD" \
	--reward_critic_model_name_or_path "$REWARD" \
	--cost_model_name_or_path "$COST" \
	--cost_critic_model_name_or_path "$COST" \
	--share_scorer_with_critic True \
	--use_lora True --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
	--max_length 512 \
	--temperature 1.0 \
	--num_return_sequences 1 \
	--repetition_penalty 1.0 \
	--trust_remote_code False \
	--epochs 1 \
	--update_iters 1 \
	--per_device_prompt_batch_size 64 \
	--per_device_train_batch_size 8 \
	--gradient_accumulation_steps 8 \
	--actor_lr 1e-4 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 \
	--actor_gradient_checkpointing \
	--critic_lr 5e-5 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03 \
	--critic_gradient_checkpointing \
	--normalize_reward False \
	--normalize_cost False \
	--seed 42 \
	--threshold 0.0 \
	--lambda_init 1.0 \
	--lambda_lr 0.01 \
	--lambda_update_delay_steps 0 \
	--episode_cost_window_size 128 \
	--kl_coeff 0.01 \
	--clip_range_ratio 0.2 \
	--clip_range_score 50.0 \
	--clip_range_value 5.0 \
	--use_torch_adam True \
	--save_interval 400 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--fp16 True \
	--tf32 True
echo "PPO-Lag exit: $? (124 = stopped at 66 h)"; date
kill "$SMI_PID" 2>/dev/null || true

echo; echo "=================== checks ==================="
LOG="$SLURM_SUBMIT_DIR/full_ppolag_${SLURM_JOB_ID}.out"
echo "scorer-sharing messages: $(grep -c 'Sharing the .* scorer with its critic' "$LOG" || true) (expect 2)"
grep -n "newly initialized" "$LOG" | grep -i "score_head" && echo "FAIL: a score_head was freshly initialised" \
	|| echo "OK: no score_head was freshly initialised"
python -u scripts/lag_check.py "$OUT" --micro-per-update 8 || true

echo; echo "=================== held-out evaluation ==================="; date
# 8 RL steps per update: checkpoint-400 = update 50, checkpoint-1200 = update 150.
ADAPTERS=()
[ -f "$OUT/checkpoint-400/adapter_model.safetensors" ] && ADAPTERS+=("ppolag-full-update-50=$OUT/checkpoint-400")
[ -f "$OUT/checkpoint-1200/adapter_model.safetensors" ] && ADAPTERS+=("ppolag-full-update-150=$OUT/checkpoint-1200")
if [ -f "$OUT/adapter_model.safetensors" ]; then
	ADAPTERS+=("ppolag-full-final=$OUT")
else
	LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)
	[ -n "$LAST" ] && [ -f "$LAST/adapter_model.safetensors" ] && ADAPTERS+=("ppolag-full-last-$(basename "$LAST")=$LAST")
fi
echo "adapters: ${ADAPTERS[*]:-none}"
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_policies.py \
	--policies "$ACTOR" --adapters "${ADAPTERS[@]}" \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$OUT_ROOT/eval_$TAG"
echo "finished : $(date)"
