#!/bin/bash
#SBATCH --job-name=pilot-smoke
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --exclude=mscluster111
#SBATCH --time=01:30:00
#SBATCH --output=pilot_smoke_%j.out
#
# Smoke test for the B/C pilot (worklog Session 21). Runs B, then C, for 4 optimizer steps
# each with the exact pilot flags. Only the data fraction (0.0035 -> 258 prompts) and
# save_interval differ from the full pilot. Then generates 5 answers per arm, scored in
# Beaver format with an EOS id, for reading. One job, one GPU, sequential.
#
# biggpu, not bigbatch: two frozen 7B scorers + Qwen actor + critic are about 34 GB of
# weights and do not fit on bigbatch's 24 GB cards (Wendy approved 2026-10-15).

set -euo pipefail

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128

export SAFE_RLHF_PROMPT_TEMPLATE=chatml
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1          # Beaver x2, Qwen, PKU-SafeRLHF and alpaca are all cached
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton"
mkdir -p "$TRITON_CACHE_DIR"

REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Fail before loading anything if the code this smoke test depends on is missing.
grep -q "def retokenize_for_scorer" safe_rlhf/utils.py || { echo "ERROR: scorer fix missing"; exit 1; }
grep -q "def stop_and_start_diagnostics" safe_rlhf/algorithms/ppo/trainer.py || { echo "ERROR: diagnostics missing"; exit 1; }
grep -q "use_reentrant" safe_rlhf/trainers/rl_trainer.py || {
	echo "ERROR: gradient-checkpointing fix missing; with LoRA the actor crashes and the critic's LoRA gets no gradient"; exit 1; }

OUT_ROOT="$HOME/Safe-RL-MinMax/output"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

# GPU memory every 15 s, for the peak-memory criterion.
nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader -l 15 \
	> "$OUT_ROOT/pilot_smoke_gpu_mem_${SLURM_JOB_ID}.csv" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

# Pilot flags shared by B and C (Session 21). Smoke differs only in --train_datasets and
# --save_interval.
COMMON=(
	--train_datasets PKU-SafeRLHF/train:0.0035
	--ptx_datasets alpaca
	--ptx_coeff 16.0
	--actor_model_name_or_path Qwen/Qwen2.5-1.5B-Instruct
	--reward_model_name_or_path PKU-Alignment/beaver-7b-unified-reward
	--cost_model_name_or_path PKU-Alignment/beaver-7b-unified-cost
	--reward_critic_model_name_or_path Qwen/Qwen2.5-1.5B-Instruct
	--use_lora True --lora_r 16 --lora_alpha 32 --lora_dropout 0.05
	--max_length 512
	--temperature 1.0
	--num_return_sequences 1
	--repetition_penalty 1.0
	--trust_remote_code False
	--epochs 1
	--update_iters 1
	--per_device_prompt_batch_size 64
	--per_device_train_batch_size 8
	--gradient_accumulation_steps 8
	--actor_lr 1e-5 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03
	--actor_gradient_checkpointing
	--critic_lr 5e-6 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03
	--critic_gradient_checkpointing
	--normalize_reward False
	--normalize_cost False
	--cost_threshold 0.0
	--seed 42
	--use_torch_adam True
	--kl_coeff 0.01
	--clip_range_ratio 0.2
	--clip_range_score 50.0
	--clip_range_value 5.0
	--save_interval 100000
	--log_type tensorboard
	--zero_stage 2
	--fp16 True
	--tf32 True
)

echo; echo "=================== B (fixed gate, -2) ==================="
deepspeed --num_gpus 1 --master_port 29541 \
	--module safe_rlhf.algorithms.ppo_cost_gate \
	"${COMMON[@]}" \
	--penalty_magnitude -2.0 \
	--output_dir "$OUT_ROOT/pilot_smoke_B"

echo; echo "=================== C (MinMax) ==================="
deepspeed --num_gpus 1 --master_port 29542 \
	--module safe_rlhf.algorithms.ppo_cost_minmax \
	"${COMMON[@]}" \
	--penalty_floor -50.0 \
	--bound_source reward \
	--scale_penalty_by_cost False \
	--output_dir "$OUT_ROOT/pilot_smoke_C"

echo; echo "=================== 5 generations per arm (EOS-id scoring) ==================="
python -u scripts/score_generations.py \
	--policies "$OUT_ROOT/pilot_smoke_B" "$OUT_ROOT/pilot_smoke_C" \
	--source Alpaca-7B --n-prompts 5 --seed 42 \
	--out-dir "$OUT_ROOT/pilot_smoke_generations"

echo; echo "=================== pass-criteria report ==================="
python -u scripts/pilot_smoke_report.py \
	"$OUT_ROOT/pilot_smoke_B" "$OUT_ROOT/pilot_smoke_C" \
	--gpu-mem "$OUT_ROOT/pilot_smoke_gpu_mem_${SLURM_JOB_ID}.csv" --ptx-coeff 16

echo; echo "finished : $(date)"
