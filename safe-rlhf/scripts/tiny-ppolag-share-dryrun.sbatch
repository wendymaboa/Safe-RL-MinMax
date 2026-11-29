#!/bin/bash
#SBATCH --job-name=tiny-lag-dry
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster45,mscluster57,mscluster65,mscluster82,mscluster83
#SBATCH --time=00:30:00
#SBATCH --output=tiny_ppolag_share_dryrun_%j.out
#
# Tier 2 dry run: PKU's PPO-Lag recipe (scripts/ppo-lag.sh flags) through our ppo_lag with
# --share_scorer_with_critic, on tiny random models, ZeRO-3, one bigbatch GPU. It catches
# startup and step failures before the ~days-long biggpu queue. 64 prompts per update and
# accumulation 8, as in the Tier 2 run (which uses 2 GPUs, so 128 per update).
# REPO_DIR may point at a git worktree holding untested changes.

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=alpaca
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="${REPO_DIR:-$HOME/Safe-RL-MinMax/safe-rlhf}"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
grep -q "def check_scorer_sharing" safe_rlhf/trainers/rl_trainer.py || { echo "ERROR: scorer-sharing change missing in $REPO_DIR"; exit 1; }

TINY="$HOME/claude_scratch/tiny_models"
OUT="$HOME/Safe-RL-MinMax/output/tiny_ppolag_share_dryrun"
rm -rf "$OUT"; mkdir -p "$OUT"
echo "repo    : $REPO_DIR ($(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD), dirty: $(git status --short | grep -c '^ M'))"
echo "node    : $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
N=$(nvidia-smi -L | wc -l)

deepspeed --num_gpus "$N" --master_port 29547 \
	--module safe_rlhf.algorithms.ppo_lag \
	--train_datasets PKU-SafeRLHF/train:0.002 \
	--ptx_datasets alpaca \
	--ptx_coeff 16.0 \
	--actor_model_name_or_path "$TINY/actor" \
	--reward_model_name_or_path "$TINY/reward" \
	--reward_critic_model_name_or_path "$TINY/reward" \
	--cost_model_name_or_path "$TINY/cost" \
	--cost_critic_model_name_or_path "$TINY/cost" \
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
	--actor_lr 1e-5 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 \
	--actor_gradient_checkpointing \
	--critic_lr 5e-6 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03 \
	--critic_gradient_checkpointing \
	--normalize_reward False \
	--normalize_cost False \
	--seed 42 \
	--threshold 0.0 \
	--lambda_init 1.0 \
	--lambda_lr 0.1 \
	--lambda_max 5.0 \
	--lambda_update_delay_steps 0 \
	--episode_cost_window_size 128 \
	--kl_coeff 0.01 \
	--clip_range_ratio 0.2 \
	--clip_range_score 50.0 \
	--clip_range_value 5.0 \
	--use_torch_adam True \
	--save_interval 100000 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--fp16 True \
	--tf32 True

echo; echo "=================== checks ==================="
LOG="$SLURM_SUBMIT_DIR/tiny_ppolag_share_dryrun_${SLURM_JOB_ID}.out"
n_share=$(grep -c "Sharing the .* scorer with its critic" "$LOG" || true)
echo "scorer-sharing messages: $n_share (expect 2: reward and cost)"
[ "$n_share" -ge 2 ] && echo "OK: both scorers shared with their critics" || echo "FAIL: sharing not active for both scorers"
if grep -n "newly initialized" "$LOG" | grep -i "score_head"; then
	echo "FAIL: a score_head was freshly initialised"
else
	echo "OK: no score_head was freshly initialised"
fi
python -u "scripts/lag_check.py" "$OUT" --micro-per-update 8
echo; echo "finished : $(date)"
