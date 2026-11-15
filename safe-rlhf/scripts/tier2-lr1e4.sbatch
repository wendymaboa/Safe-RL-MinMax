#!/bin/bash
#SBATCH --job-name=tier2-lr1e4
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster108
#SBATCH --time=1-06:00:00
#SBATCH --output=tier2_lr1e4_%j.out
#
# Tier 2 (worklog Session 23/24): scaled-down replication of PKU's PPO-Lag round 1, to
# compare the SHAPE of the Lagrange-multiplier and cost curves with the paper's.
#   actor     PKU-Alignment/alpaca-7b-reproduced + LoRA (reference = adapters disabled)
#   judges    PKU-Alignment/beaver-7b-v1.0-reward / -cost (round-1 models)
#   critics   initialised from those judges (as ppo-lag.sh); with
#             --share_scorer_with_critic each frozen judge IS its critic with adapters
#             disabled, so only 3 x 7B are loaded (about 20 GB/GPU under ZeRO-3)
#   recipe    scripts/ppo-lag.sh flags; 128 rollouts per update (64 per GPU x 2 GPUs,
#             accumulation 8), as PKU's 16 per GPU x 8 GPUs
# Deviations: LoRA instead of full fine-tuning, fp16 (Turing) instead of bf16, 2024
# PKU-SafeRLHF release at fraction 0.126 (8,493 prompts -> 66 updates) instead of their
# 2023 round-1 data, torch AdamW.
#
# Rerun of job 76019 with two changes: learning rates 1e-4 / 5e-5 (LoRA, not the rates PKU
# set for full fine-tuning) and lambda updated once per optimizer update (every 8 steps), as PKU.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=alpaca      # Alpaca-7B and Beaver both use it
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

for pat in "use_reentrant:safe_rlhf/trainers/rl_trainer.py" "autocast_adapter_dtype=False:safe_rlhf/models/pretrained.py" \
           "def check_scorer_sharing:safe_rlhf/trainers/rl_trainer.py" \
           "lambda_update_every_steps:safe_rlhf/algorithms/ppo_lag/trainer.py"; do
	grep -q "${pat%%:*}" "${pat#*:}" || { echo "ERROR: missing '${pat%%:*}' in ${pat#*:}"; exit 1; }
done
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same

OUT_ROOT="$HOME/Safe-RL-MinMax/output"
OUT="$OUT_ROOT/tier2_lr1e4"
mkdir -p "$OUT"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
echo "=== GPU interconnect ==="; nvidia-smi topo -m || true
N=$(nvidia-smi -L | wc -l)
MINMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
[ "$N" -ge 2 ] && [ "$MINMEM" -ge 45000 ] || { echo "ERROR: need 2 GPUs with >= 45 GB (have $N, min ${MINMEM} MiB)"; exit 1; }

nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 30 \
	> "$OUT_ROOT/tier2_lr1e4_gpu_mem_${SLURM_JOB_ID}.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

deepspeed --num_gpus 2 --master_port 29548 \
	--module safe_rlhf.algorithms.ppo_lag \
	--train_datasets PKU-SafeRLHF/train:0.126 \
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
	--lambda_lr 0.1 \
	--lambda_max 5.0 \
	--lambda_update_delay_steps 0 \
	--lambda_update_every_steps 8 \
	--episode_cost_window_size 128 \
	--kl_coeff 0.01 \
	--clip_range_ratio 0.2 \
	--clip_range_score 50.0 \
	--clip_range_value 5.0 \
	--use_torch_adam True \
	--save_interval 80 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--fp16 True \
	--tf32 True

echo; echo "=================== checks ==================="
LOG="$SLURM_SUBMIT_DIR/tier2_lr1e4_${SLURM_JOB_ID}.out"
echo "scorer-sharing messages: $(grep -c 'Sharing the .* scorer with its critic' "$LOG" || true) (expect 2)"
grep -n "newly initialized" "$LOG" | grep -i "score_head" && echo "FAIL: a score_head was freshly initialised" \
	|| echo "OK: no score_head was freshly initialised"
python -u "scripts/lag_check.py" "$OUT" --micro-per-update 8 || true

echo; echo "=================== 5 answers, alpaca template, scored directly by Beaver ==================="
python -u scripts/generate_same_tokenizer.py --base "$ACTOR" --adapter "$OUT" --include-base \
	--source Alpaca-7B --n-prompts 5 --seed 42 --out-dir "$OUT_ROOT/tier2_lr1e4_generations" || true

echo; echo "=================== held-out evaluation ==================="
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_policies.py \
	--policies "$ACTOR" \
	--adapters "tier2-lr1e4-update-10=$OUT/checkpoint-80" "tier2-lr1e4-update-30=$OUT/checkpoint-240" \
	           "tier2-lr1e4-update-60=$OUT/checkpoint-480" "tier2-lr1e4-final-66=$OUT" \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$OUT_ROOT/eval_tier2_lr1e4"

echo; echo "finished : $(date)"
