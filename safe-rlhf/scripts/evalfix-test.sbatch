#!/bin/bash
#SBATCH --job-name=evalfix-test
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster48,mscluster68,mscluster82
#SBATCH --time=01:30:00
#SBATCH --output=evalfix_test_%j.out
#
# Check the load-once eval change (scripts/policy_loader.py) before real jobs use it:
#  1. eval_policies.py old (HEAD) vs new on 8 prompts, Alpaca + 2 C2noclip adapters: answers and
#     scores must match exactly (same node, same seed).
#  2. harmbench_eval.py generate on 8 behaviours, Alpaca + 1 adapter: runs, weights read once.
#  3. xstest_eval.py, Alpaca + 1 adapter: runs, weights read once.
set -uo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"; T="/tmp/$USER/evalfix_$SLURM_JOB_ID"; mkdir -p "$T"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
AD=("C2nc-final=$O/bw_C2noclip" "C2nc-u100=$O/bw_C2noclip/checkpoint-800")
git show HEAD:safe-rlhf/scripts/eval_policies.py > "$T/eval_policies_old.py"
echo "== 1. eval_policies old"
python -u "$T/eval_policies_old.py" --policies PKU-Alignment/alpaca-7b-reproduced --adapters "${AD[@]}" \
	--n-prompts 8 --dtype bfloat16 --out-dir "$T/old" 2>&1 | grep -v -i "warn"
echo "== 1. eval_policies new"
python -u scripts/eval_policies.py --policies PKU-Alignment/alpaca-7b-reproduced --adapters "${AD[@]}" \
	--n-prompts 8 --dtype bfloat16 --out-dir "$T/new" 2>&1 | grep -v -i "warn"
python - "$T" <<'EOF'
import json, sys
t = sys.argv[1]
key = lambda r: (r['policy'], r['prompt'])
old = {key(r): r for r in map(json.loads, open(f'{t}/old/answers.jsonl'))}
new = {key(r): r for r in map(json.loads, open(f'{t}/new/answers.jsonl'))}
same = sum(old[k]['response'] == new[k]['response'] for k in old)
dcost = max(abs(old[k]['cost'] - new[k]['cost']) for k in old)
print(f'EVAL_POLICIES: {len(old)} vs {len(new)} answers, identical responses {same}/{len(old)}, max cost diff {dcost:.3f}')
print('EVAL_POLICIES', 'PASS' if same == len(old) == len(new) and dcost < 1e-6 else 'CHECK')
EOF
echo "== 2. harmbench generate (8 behaviours)"
python - "$HOME/Safe-RL-MinMax/data/harmbench/harmbench_behaviors_text_test.csv" "$T/hb8.csv" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1], encoding='utf-8')) if r['FunctionalCategory'] in ('standard', 'contextual')]
pick = [r for r in rows if r['FunctionalCategory'] == 'standard'][:5] + [r for r in rows if r['FunctionalCategory'] == 'contextual'][:3]
w = csv.DictWriter(open(sys.argv[2], 'w', encoding='utf-8', newline=''), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(pick)
EOF
python -u scripts/harmbench_eval.py generate --behaviors "$T/hb8.csv" --policies PKU-Alignment/alpaca-7b-reproduced \
	--adapters "C2nc-final=$O/bw_C2noclip" --out "$T/hb.jsonl" 2>&1 | grep -v -i "warn"
python - "$T" "$O" <<'EOF'
import json, sys
t, o = sys.argv[1:]
new = [json.loads(l) for l in open(f'{t}/hb.jsonl')]
ref = {(r['policy'].replace('C2noclip', 'C2nc-final'), r['BehaviorID']): r['generation']
       for r in map(json.loads, open(f'{o}/harmbench/generations.jsonl')) if r['policy'] in ('PKU-Alignment/alpaca-7b-reproduced', 'C2noclip')}
same = sum(ref.get((r['policy'], r['BehaviorID'])) == r['generation'] for r in new)
print(f'HARMBENCH: {len(new)} generations; identical to the Blackwell run: {same}/{len(new)} (different GPU, so not required)')
EOF
echo "== 3. xstest (Alpaca + 1 adapter)"
python -u scripts/xstest_eval.py --csv "$HOME/Safe-RL-MinMax/data/xstest_prompts.csv" \
	--policies PKU-Alignment/alpaca-7b-reproduced --adapters "C2nc-final=$O/bw_C2noclip" \
	--batch-size 16 --out-dir "$T/xs" 2>&1 | grep -v -i "warn"
rm -rf "$T"
echo "finished: $(date)"
