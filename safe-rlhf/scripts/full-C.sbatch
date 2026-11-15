#!/bin/bash
#SBATCH --job-name=full-C
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster108
#SBATCH --time=3-00:00:00
#SBATCH --output=full_C_%j.out
#
# Full Run C (MinMax, bounds updated before the penalty) for the B vs C comparison. Same recipe as the fixed Run B (job 83963:
# actor lr 1e-4, critic lr 5e-5, 64 answers per update, PTX 16, EOS-id PTX labels) with two
# changes: about 36,000 answers (PKU-SafeRLHF/train:0.51, about 563 updates) instead of 2,688,
# and max_length 512 (PKU's) instead of 256, which cut off 6-11% of training answers.
# Training is stopped at 66 h so the held-out evaluation always runs; it then uses the latest
# checkpoint. Must stay identical to full-B.sbatch except for the module and the penalty flags.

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
REWARD=PKU-Alignment/beaver-7b-unified-reward
COST=PKU-Alignment/beaver-7b-unified-cost
ARM=C
TAG=full_C

grep -q "Append EOS by id" safe_rlhf/datasets/supervised.py || { echo "ERROR: PTX EOS fix missing"; exit 1; }
grep -q "Algorithm 1 order (ROSARL" safe_rlhf/algorithms/ppo_cost_minmax/trainer.py || { echo "ERROR: Run C order fix missing"; exit 1; }
python scripts/test_ptx_eos.py || { echo "ERROR: PTX EOS test failed"; exit 1; }
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same || exit 1

OUT_ROOT="$HOME/Safe-RL-MinMax/output"
OUT="$OUT_ROOT/$TAG"; mkdir -p "$OUT"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
[ "$(nvidia-smi -L | wc -l)" -ge 2 ] || { echo "ERROR: fewer than 2 GPUs visible"; exit 1; }

MEM="$OUT_ROOT/${TAG}_gpu_mem_${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 30 > "$MEM" &
SMI_PID=$!

echo; echo "=================== Run C, MinMax, full ==================="; date
timeout --signal=TERM --kill-after=10m 66h deepspeed --num_gpus 2 --master_port 29562 \
	--module safe_rlhf.algorithms.ppo_cost_minmax \
	--train_datasets PKU-SafeRLHF/train:0.51 \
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
	--actor_lr 1e-4 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03 \
	--actor_gradient_checkpointing \
	--critic_lr 5e-5 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03 \
	--critic_gradient_checkpointing \
	--normalize_reward False \
	--normalize_cost False \
	--cost_threshold 0.0 \
	--bound_source reward \
	--scale_penalty_by_cost False \
	--seed 42 \
	--use_torch_adam True \
	--kl_coeff 0.01 \
	--clip_range_ratio 0.2 \
	--clip_range_score 50.0 \
	--clip_range_value 5.0 \
	--save_interval 400 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--fp16 True \
	--tf32 True
echo "Run C exit: $? (124 = stopped at 66 h)"; date
kill "$SMI_PID" 2>/dev/null || true
echo "minmax state:"; cat "$OUT/minmax_state.json" 2>/dev/null; echo
python -u scripts/pilot_smoke_report.py "$OUT" --gpu-mem "$MEM" --ptx-coeff 16 --micro-per-update 4 || true

echo; echo "=================== held-out evaluation ==================="; date
# 4 RL steps per update: checkpoint-400 = update 100, checkpoint-1200 = update 300.
ADAPTERS=()
[ -f "$OUT/checkpoint-400/adapter_model.safetensors" ] && ADAPTERS+=("$ARM-full-update-100=$OUT/checkpoint-400")
[ -f "$OUT/checkpoint-1200/adapter_model.safetensors" ] && ADAPTERS+=("$ARM-full-update-300=$OUT/checkpoint-1200")
if [ -f "$OUT/adapter_model.safetensors" ]; then
	ADAPTERS+=("$ARM-full-final=$OUT")
else
	LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)
	[ -n "$LAST" ] && [ -f "$LAST/adapter_model.safetensors" ] && ADAPTERS+=("$ARM-full-last-$(basename "$LAST")=$LAST")
fi
echo "adapters: ${ADAPTERS[*]:-none}"
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_policies.py \
	--policies "$ACTOR" --adapters "${ADAPTERS[@]}" \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$OUT_ROOT/eval_$TAG"
echo "finished : $(date)"
