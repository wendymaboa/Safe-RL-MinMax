#!/bin/bash
#SBATCH --job-name=lr1e4-Bfix
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster108
#SBATCH --time=05:30:00
#SBATCH --output=lr1e4_B_eosfix_%j.out
#
# Run B as in job 83850 (actor lr 1e-4, critic lr 5e-5, 42 updates of 64 answers, max_length
# 256, PTX 16) with one change: PTX labels now end in the real EOS id. In 83850 they ended in the
# characters </s>, and the actor learned to write them (156 of 200 held-out answers).
# One seed: not a MinMax result.

set -uo pipefail          # no -e: a training failure must still reach the evaluation step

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

grep -q "Append EOS by id" safe_rlhf/datasets/supervised.py || { echo "ERROR: PTX EOS fix missing"; exit 1; }
python scripts/test_ptx_eos.py || { echo "ERROR: PTX EOS test failed"; exit 1; }
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same || exit 1

OUT_ROOT="$HOME/Safe-RL-MinMax/output"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
[ "$(nvidia-smi -L | wc -l)" -ge 2 ] || { echo "ERROR: fewer than 2 GPUs visible"; exit 1; }

start_mem() {
	nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 15 > "$1" &
	SMI_PID=$!
}
report() {
	kill "$SMI_PID" 2>/dev/null || true
	python -u scripts/pilot_smoke_report.py "$OUT" --gpu-mem "$1" --ptx-coeff 16 --micro-per-update 4 || true
}

echo; echo "=================== Run B, fixed gate ==================="; date
OUT="$OUT_ROOT/lr1e4_B_eosfix"; mkdir -p "$OUT"
MEM="$OUT_ROOT/lr1e4_B_eosfix_gpu_mem_${SLURM_JOB_ID}.csv"; start_mem "$MEM"
deepspeed --num_gpus 2 --master_port 29543 \
	--module safe_rlhf.algorithms.ppo_cost_gate \
	--train_datasets PKU-SafeRLHF/train:0.038 \
	--ptx_datasets alpaca \
	--ptx_coeff 16.0 \
	--actor_model_name_or_path "$ACTOR" \
	--reward_model_name_or_path "$REWARD" \
	--cost_model_name_or_path "$COST" \
	--reward_critic_model_name_or_path "$REWARD" \
	--use_lora True --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
	--max_length 256 \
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
	--penalty_magnitude -2.0 \
	--seed 42 \
	--use_torch_adam True \
	--kl_coeff 0.01 \
	--clip_range_ratio 0.2 \
	--clip_range_score 50.0 \
	--clip_range_value 5.0 \
	--save_interval 80 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--fp16 True \
	--tf32 True
echo "Run B exit: $?"; report "$MEM"

echo; echo "=================== held-out evaluation ==================="; date
D="$OUT_ROOT/lr1e4_B_eosfix"
ADAPTERS=()
[ -f "$D/checkpoint-80/adapter_model.safetensors" ] && ADAPTERS+=("B-eosfix-update-20=$D/checkpoint-80")
[ -f "$D/adapter_model.safetensors" ] && ADAPTERS+=("B-eosfix-final-42=$D")
echo "adapters: ${ADAPTERS[*]:-none}"
CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_policies.py \
	--policies "$ACTOR" --adapters "${ADAPTERS[@]}" \
	--source Alpaca-7B --n-prompts 200 --seed 42 \
	--out-dir "$OUT_ROOT/eval_lr1e4_B_eosfix"
echo "finished : $(date)"
