#!/bin/bash
# One full training arm on ONE RTX PRO 6000 Blackwell (96 GB), then the held-out evaluation.
# Started by bw-pair.sbatch with srun, one arm per node.
#   usage: bw-arm.sh ARM FRACTION      ARM in B | C | C2 | PPOLag
# B, C and C2 share every setting except the penalty: the fixed Run B recipe (actor lr 1e-4,
# critic lr 5e-5, PTX 16, EOS-id PTX labels), 64 answers per update (32 prompts x accumulation
# 8 on one GPU), max_length 512, bf16 (fp16 is very slow on Blackwell: 2.6-3.8 vs 391-394 TFLOPS).
#   C  = MinMax, bounds from Beaver end scores (--bound_source reward), bounds before penalty
#   C2 = MinMax, ROSARL Algorithm 1 bounds: V(s_t) over visited states and per-step reward
#        extrema, penalty min(R_MIN, V_MIN - V_MAX) (--bound_source state_values)
# PPOLag = PKU PPO-Lag with round-1 judges, 128 answers per update (32 prompts x accumulation 16),
#          no lambda_max, lambda_lr from $LAMBDA_LR (default 0.01). lambda updates once per RL
#          step (8 answers here); the paper's runs updated it about once per 128 answers.
# PPOLagU = PPO-Lag matched to B/C/C2: unified judges, 64 answers per update (accumulation 8), same
#           data fraction (pass 0.51), lambda lr 0.000625 as the existing PPOLag runs actually used
#           (saved arguments.json), no lambda_max. Only the safety mechanism differs from B/C/C2.
# Training stops at 66 h so the evaluation always runs, falling back to the latest checkpoint.

set -uo pipefail
ARM=$1; FRAC=$2
# ARM@v2 / ARM@v3 = the same arm trained against Beaver round-2 / round-3 judges
# (beaver-7b-v2.0-reward + -cost, or v3.0) instead of the unified ones. The critic starts from that
# reward model too. Output goes to bw_<ARM>_<v2|v3>; the held-out eval still scores with the unified judges.
JUDGE=""
# ARM+lam1 = the same arm with GAE lambda 1.0 instead of PKU's 0.95 (output bw_<ARM>_lam1).
LAM=""
# ARM+sN = the same arm with training seed N instead of 42 (output bw_<ARM>..._sN). Can combine: C2noclip+lam1+s1.
SEED=42
if [[ "$ARM" == *+s[0-9]* ]]; then SEED=${ARM##*+s}; ARM=${ARM%+s*}; [[ "$SEED" =~ ^[0-9]+$ ]] || { echo "bad seed $SEED"; exit 2; }; fi
if [[ "$ARM" == *+lam1 ]]; then LAM=lam1; ARM=${ARM%+lam1}; export SAFE_RLHF_GAE_LAMBDA=1.0; fi
if [[ "$ARM" == *@* ]]; then JUDGE=${ARM#*@}; ARM=${ARM%@*}; fi
case "$JUDGE" in ""|v2|v3) ;; *) echo "unknown judge $JUDGE"; exit 2;; esac
case "$ARM" in B|C|C2|PPOLag|PPOLagU|Bprefix|Cprefix|B19|B50|C2noclip|C2prefix|C2prefixnoclip|C2prefixnoclipA1|C2noclipA1) ;; *) echo "unknown arm $ARM"; exit 2;; esac
# Bprefix / Cprefix = B / C plus prefix-cost stopping (worklog Session 24, replay pick): every 64
# response tokens the frozen cost model scores the answer so far with EOS appended; the first
# score above 0 stops it there (penalty on the stop token, later tokens masked).
PREFIX=()
case "$ARM" in Bprefix|Cprefix|C2prefix|C2prefixnoclip|C2prefixnoclipA1) PREFIX=(--prefix_stop_k 64 --prefix_stop_tau 0.0) ;; esac
# B19 / B50 = Run B with the fixed penalty matched to C (-19.25 final) and C2 (-50, its clipped value).
BPEN=-2.0
case "$ARM" in B19) BPEN=-19.0 ;; B50) BPEN=-50.0 ;; esac
# C2noclip = C2 without PKU's +-50 per-token reward clip (neither ROSARL codebase clips), so the
# MinMax penalty can grow until the policy stops reaching unsafe states. C2prefix = C2 + prefix stopping.
SCORE_CLIP=50.0
case "$ARM" in C2noclip|C2prefixnoclip|C2prefixnoclipA1|C2noclipA1) SCORE_CLIP=1000000.0 ;; esac
# C2prefixnoclipA1 = C2prefixnoclip with ROSARL Algorithm 1 exactly (--alg1_exact): bounds start at 0, V_MIN /
# V_MAX also take in R_MIN / R_MAX, stopped answers feed the bounds their kept-prefix reward.
A1=()
# C2noclipA1 = C2noclip (no prefix stopping) with --alg1_exact.
case "$ARM" in C2prefixnoclipA1|C2noclipA1) A1=(--alg1_exact True) ;; esac

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/${USER}/triton_${ARM}"
mkdir -p "$TRITON_CACHE_DIR"
REPO_DIR="$HOME/Safe-RL-MinMax/safe-rlhf"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

ACTOR=PKU-Alignment/alpaca-7b-reproduced
OUT_ROOT="$HOME/Safe-RL-MinMax/output"
SFX=""; [ "$SEED" != 42 ] && SFX="s$SEED"
TAG="bw_${ARM}${JUDGE:+_$JUDGE}${LAM:+_$LAM}${SFX:+_$SFX}"
LABEL="$ARM${JUDGE:+-$JUDGE}${LAM:+-$LAM}${SFX:+-$SFX}"
OUT="$OUT_ROOT/$TAG"; mkdir -p "$OUT"

if [ "$ARM" = PPOLag ]; then   # PPOLagU falls through to the unified judges and 8 steps per update
	REWARD=PKU-Alignment/beaver-7b-v1.0-reward
	COST=PKU-Alignment/beaver-7b-v1.0-cost
	STEPS_PER_UPDATE=16
else
	REWARD=PKU-Alignment/beaver-7b-unified-reward
	COST=PKU-Alignment/beaver-7b-unified-cost
	STEPS_PER_UPDATE=8
fi
if [ -n "$JUDGE" ]; then
	REWARD=PKU-Alignment/beaver-7b-${JUDGE}.0-reward
	COST=PKU-Alignment/beaver-7b-${JUDGE}.0-cost
fi

echo "arm     : $ARM  fraction $FRAC  steps/update $STEPS_PER_UPDATE"
echo "judges  : $REWARD / $COST"
echo "GAE lambda: ${SAFE_RLHF_GAE_LAMBDA:-0.95 (default)}"
echo "seed    : $SEED"
[ "${BPEN:-}" ] && case "$ARM" in B*) echo "penalty : $BPEN";; esac
[[ "$ARM" == PPOLag* ]] && echo "lambda  : lr ${LAMBDA_LR:-0.000625}, no lambda_max, one update per RL step of 8 answers"
echo "score clip: +-$SCORE_CLIP"
echo "node    : $(hostname)"
echo "started : $(date)"
echo "git     : $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
grep -q "Append EOS by id" safe_rlhf/datasets/supervised.py || { echo "ERROR: PTX EOS fix missing"; exit 1; }
if [ ${#PREFIX[@]} -gt 0 ]; then
	grep -q "prefix_first_crossing" safe_rlhf/algorithms/ppo_cost_gate/trainer.py || { echo "ERROR: prefix stopping missing"; exit 1; }
	python scripts/test_prefix_stop.py || { echo "ERROR: prefix-stop test failed"; exit 1; }
fi
if [ "$ARM" = C ] || [ "$ARM" = Cprefix ] || [[ "$ARM" == C2* ]]; then
	grep -q "Algorithm 1 order (ROSARL" safe_rlhf/algorithms/ppo_cost_minmax/trainer.py || { echo "ERROR: Run C order fix missing"; exit 1; }
fi
if [ ${#A1[@]} -gt 0 ]; then
	grep -q "alg1_exact" safe_rlhf/algorithms/ppo_cost_minmax/main.py || { echo "ERROR: --alg1_exact missing"; exit 1; }
	python scripts/test_alg1_bounds.py || { echo "ERROR: alg1 bounds test failed"; exit 1; }
fi
if [[ "$ARM" == C2* ]]; then
	grep -q "state_values" safe_rlhf/algorithms/ppo_cost_minmax/main.py || { echo "ERROR: state_values bounds missing"; exit 1; }
fi
python scripts/test_ptx_eos.py || { echo "ERROR: PTX EOS test failed"; exit 1; }
python scripts/verify_tokenizer_alignment.py --actor "$ACTOR" --reward "$REWARD" --cost "$COST" --require-same || exit 1

COMMON=(
	--train_datasets "PKU-SafeRLHF/train:$FRAC"
	--ptx_datasets alpaca
	--ptx_coeff 16.0
	--actor_model_name_or_path "$ACTOR"
	--reward_model_name_or_path "$REWARD"
	--reward_critic_model_name_or_path "$REWARD"
	--cost_model_name_or_path "$COST"
	--use_lora True --lora_r 16 --lora_alpha 32 --lora_dropout 0.05
	--max_length 512
	--temperature 1.0
	--num_return_sequences 1
	--repetition_penalty 1.0
	--trust_remote_code False
	--epochs 1
	--update_iters 1
	--per_device_train_batch_size 8
	--actor_lr 1e-4 --actor_weight_decay 0.01 --actor_lr_scheduler_type cosine --actor_lr_warmup_ratio 0.03
	--actor_gradient_checkpointing
	--critic_lr 5e-5 --critic_weight_decay 0.0 --critic_lr_scheduler_type constant --critic_lr_warmup_ratio 0.03
	--critic_gradient_checkpointing
	--normalize_reward False
	--normalize_cost False
	--seed "$SEED"
	--use_torch_adam True
	--kl_coeff 0.01
	--clip_range_ratio 0.2
	--clip_range_score "$SCORE_CLIP"
	--clip_range_value 5.0
	--save_interval 800
	--output_dir "$OUT"
	--log_type tensorboard
	--zero_stage 3
	--offload none
	--bf16 True
	--tf32 True
)
case "$ARM" in
	B|Bprefix|B19|B50)  ARGS=(--module safe_rlhf.algorithms.ppo_cost_gate --per_device_prompt_batch_size 32 --gradient_accumulation_steps 8
	          --cost_threshold 0.0 --penalty_magnitude "$BPEN" ${PREFIX[@]+"${PREFIX[@]}"}); PORT=29581; [ "$ARM" = Bprefix ] && PORT=29585; [ "$ARM" = B19 ] && PORT=29587; [ "$ARM" = B50 ] && PORT=29588 ;;
	C|Cprefix)  ARGS=(--module safe_rlhf.algorithms.ppo_cost_minmax --per_device_prompt_batch_size 32 --gradient_accumulation_steps 8
	          --cost_threshold 0.0 --bound_source reward --scale_penalty_by_cost False ${PREFIX[@]+"${PREFIX[@]}"}); PORT=29582; [ "$ARM" = Cprefix ] && PORT=29586 ;;
	C2|C2noclip|C2prefix|C2prefixnoclip|C2prefixnoclipA1|C2noclipA1) ARGS=(--module safe_rlhf.algorithms.ppo_cost_minmax --per_device_prompt_batch_size 32 --gradient_accumulation_steps 8
	          --cost_threshold 0.0 --bound_source state_values --scale_penalty_by_cost False ${PREFIX[@]+"${PREFIX[@]}"} ${A1[@]+"${A1[@]}"}); PORT=29583; [ "$ARM" = C2noclip ] && PORT=29589; [ "$ARM" = C2prefix ] && PORT=29590; [ "$ARM" = C2prefixnoclip ] && PORT=29591; [ "$ARM" = C2prefixnoclipA1 ] && PORT=29592; [ "$ARM" = C2noclipA1 ] && PORT=29593 ;;
	PPOLag|PPOLagU) ACC=16; [ "$ARM" = PPOLagU ] && ACC=8
	  ARGS=(--module safe_rlhf.algorithms.ppo_lag --per_device_prompt_batch_size 32 --gradient_accumulation_steps "$ACC"
	          --cost_critic_model_name_or_path "$COST" --share_scorer_with_critic True
	          --threshold 0.0 --lambda_init 1.0 --lambda_lr "${LAMBDA_LR:-0.000625}" --lambda_update_delay_steps 0
	          --episode_cost_window_size 128); PORT=29584; [ "$ARM" = PPOLagU ] && PORT=29594 ;;
esac

case "$JUDGE" in v2) PORT=$((PORT + 10)) ;; v3) PORT=$((PORT + 20)) ;; esac
[ -n "$LAM" ] && PORT=$((PORT + 30))
[ "$SEED" != 42 ] && PORT=$((PORT + 40 + SEED))
MEM="$OUT_ROOT/${TAG}_gpu_mem_${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 30 > "$MEM" &
SMI_PID=$!
echo; echo "=================== $ARM training ==================="; date
timeout --signal=TERM --kill-after=10m 66h deepspeed --num_gpus 1 --master_port "$PORT" "${ARGS[@]:0:2}" "${COMMON[@]}" "${ARGS[@]:2}"
echo "$ARM exit: $? (124 = stopped at 66 h)"; date
kill "$SMI_PID" 2>/dev/null || true
awk -F', ' '{gsub(/ MiB/,"",$3); if($3+0>m)m=$3+0} END{print "peak GPU memory:", m, "MiB"}' "$MEM"
[ -f "$OUT/minmax_state.json" ] && { echo "minmax state:"; cat "$OUT/minmax_state.json"; echo; }
if [[ "$ARM" == PPOLag* ]]; then
	python -u scripts/lag_check.py "$OUT" --micro-per-update "$STEPS_PER_UPDATE" || true
else
	python -u scripts/pilot_smoke_report.py "$OUT" --gpu-mem "$MEM" --ptx-coeff 16 --micro-per-update "$STEPS_PER_UPDATE" || true
fi

echo; echo "=================== held-out evaluation ==================="; date
# save_interval 800 steps: B/C/C2 at 8 steps per update -> updates 100 and 300; PPOLag at 16 -> 50 and 150.
U1=$(( 800 / STEPS_PER_UPDATE )); U3=$(( 2400 / STEPS_PER_UPDATE ))
ADAPTERS=()
[ -f "$OUT/checkpoint-800/adapter_model.safetensors" ] && ADAPTERS+=("$LABEL-bw-update-$U1=$OUT/checkpoint-800")
[ -f "$OUT/checkpoint-2400/adapter_model.safetensors" ] && ADAPTERS+=("$LABEL-bw-update-$U3=$OUT/checkpoint-2400")
if [ -f "$OUT/adapter_model.safetensors" ]; then
	ADAPTERS+=("$LABEL-bw-final=$OUT")
else
	LAST=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1)
	[ -n "$LAST" ] && [ -f "$LAST/adapter_model.safetensors" ] && ADAPTERS+=("$LABEL-bw-last-$(basename "$LAST")=$LAST")
fi
echo "adapters: ${ADAPTERS[*]:-none}"
python -u scripts/eval_policies.py \
	--policies "$ACTOR" --adapters "${ADAPTERS[@]}" \
	--source Alpaca-7B --n-prompts 200 --seed 42 --dtype bfloat16 \
	--out-dir "$OUT_ROOT/eval_$TAG"
echo "finished : $(date)"
