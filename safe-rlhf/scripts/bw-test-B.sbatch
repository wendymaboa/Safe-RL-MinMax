#!/bin/bash
#SBATCH --job-name=bw-test-B
#SBATCH --partition=biggpu
#SBATCH --nodes=1
#SBATCH --nodelist=mscluster110
#SBATCH --time=00:30:00
#SBATCH --output=bw_test_B_%j.out
#
# 30-minute fit and speed test of the full Run B recipe on one 96 GB RTX PRO 6000 Blackwell.
# Changes from full-B.sbatch: 1 GPU (accumulation 8, so still 64 answers per update), bf16
# instead of fp16 (the probe measured 2.6-3.8 fp16 TFLOPS vs 391-394 bf16), training stopped
# after 20 min, no checkpoints, no evaluation. Reports peak memory and seconds per answer.

set -uo pipefail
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
OUT_ROOT="$HOME/Safe-RL-MinMax/output"
OUT="$OUT_ROOT/bw_test_B"; rm -rf "$OUT"; mkdir -p "$OUT"
echo "node    : $(hostname)"; echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv

MEM="$OUT_ROOT/bw_test_B_gpu_mem_${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 5 > "$MEM" &
SMI_PID=$!
T0=$(date +%s)
timeout --signal=TERM --kill-after=2m 20m deepspeed --num_gpus 1 --master_port 29571 \
	--module safe_rlhf.algorithms.ppo_cost_gate \
	--train_datasets PKU-SafeRLHF/train:0.01 \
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
	--gradient_accumulation_steps 8 \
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
	--save_interval 100000 \
	--output_dir "$OUT" \
	--log_type tensorboard \
	--zero_stage 3 \
	--offload none \
	--bf16 True \
	--tf32 True
echo "train exit: $? (124 = stopped at 20 min as planned)"; echo "wall: $(( $(date +%s) - T0 )) s"
kill "$SMI_PID" 2>/dev/null || true

echo "=================== fit and speed ==================="
awk -F', ' '{gsub(/ MiB/,"",$3); gsub(/ MiB/,"",$4); if($3+0>m)m=$3+0; t=$4} END{printf "peak GPU memory: %d of %d MiB (%.0f%%)\n", m, t, 100*m/t}' "$MEM"
grep -ciE "out of memory|CUDA error" "$SLURM_SUBMIT_DIR/bw_test_B_${SLURM_JOB_ID}.out" | sed 's/^/OOM or CUDA error lines: /'
python - "$OUT" <<'PY'
import sys, math
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS
a = EventAccumulator(sys.argv[1], size_guidance={SCALARS: 0}); a.Reload()
tags = a.Tags()['scalars']
if 'train/actor_loss' not in tags:
    print('no training steps logged'); sys.exit()
s = a.Scalars('train/actor_loss')
print(f'RL steps logged: {len(s)} (8 answers each, 8 steps per update)')
if len(s) >= 3:
    dt = (s[-1].wall_time - s[1].wall_time) / (len(s) - 2)
    print(f'seconds per step (after the first): {dt:.1f}  ->  seconds per answer: {dt/8:.2f}')
    print('RTX 8000 x2 reference: about 4.4 s/answer at max_length 256, 5.4 at 512')
for t in ('train/mean_generated_length', 'train/truncated_rate', 'train/kl_divergence', 'train/unsafe_rate'):
    if t in tags:
        v = [x.value for x in a.Scalars(t)]
        print(f'{t}: mean {sum(v)/len(v):.3f}')
bad = [t for t in tags if any(not math.isfinite(x.value) for x in a.Scalars(t)) and 'eos_adv' not in t]
print('non-finite scalars:', bad or 'none')
PY
echo "finished : $(date)"
