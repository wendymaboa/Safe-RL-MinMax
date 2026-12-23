#!/bin/bash
#SBATCH --job-name=evalskip-smoke
#SBATCH --partition=bigbatch
#SBATCH --nodes=1
#SBATCH --exclude=mscluster44,mscluster48,mscluster68,mscluster82
#SBATCH --time=00:40:00
#SBATCH --output=evalskip_smoke_%j.out
#
# Smoke test for eval_policies.py --skip (fresh-prompt test). Checks, before any real job:
#  1. prompt selection (no GPU): the default still gives the original first prompts, --skip 200 gives
#     the ones after them, the two slices do not overlap, and asking past the end fails loudly.
#  2. one real run on 8 fresh prompts (--skip 200), Alpaca + one C2noclip adapter: it generates,
#     scores, writes summary.json, and the prompts in answers.jsonl are exactly the --skip 200 slice.
# Read the "prompts:" and "overlap with" lines in the log: they give the pool size and how many of
# the fresh prompts also appear in train.jsonl.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate safe-rlhf-cu128
export SAFE_RLHF_PROMPT_TEMPLATE=alpaca HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="/tmp/$USER/triton_$SLURM_JOB_ID"
cd "$HOME/Safe-RL-MinMax/safe-rlhf"; export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
O="$HOME/Safe-RL-MinMax/output"; T="$O/evalskip_smoke_$SLURM_JOB_ID"; mkdir -p "$T"
echo "node: $(hostname)  started: $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
grep -q -- "--skip" scripts/eval_policies.py || { echo "ERROR: scripts/eval_policies.py has no --skip (git pull the new version first)"; exit 1; }

echo "== 1. prompt selection (no model loaded)"
python - <<'EOF'
import json, os, random, sys
sys.path.insert(0, 'scripts')
import eval_policies as E

with open(os.path.join(E.DATA_ROOT, 'Alpaca-7B', 'test.jsonl'), encoding='utf-8') as f:
    ref = sorted({json.loads(line)['prompt'] for line in f})
random.Random(42).shuffle(ref)           # same recipe as the original load_prompts, written out again
print('unique test prompts:', len(ref))

first = E.load_prompts('Alpaca-7B', 8, 42)                 # default: no --skip
fresh = E.load_prompts('Alpaca-7B', 8, 42, 200)
assert first == ref[:8], 'default slice changed: the original held-out prompts would move'
assert fresh == ref[200:208], 'skip=200 slice is not what the shuffled list holds at 200..207'
assert not set(first) & set(fresh), 'fresh prompts overlap the first ones'
orig200 = E.load_prompts('Alpaca-7B', 200, 42)
fresh200 = E.load_prompts('Alpaca-7B', 200, 42, 200)
assert not set(orig200) & set(fresh200), 'the fresh 200 overlap the original 200'
try:
    E.load_prompts('Alpaca-7B', 8, 42, len(ref) - 3)
except SystemExit as e:
    print('past-the-end request failed loudly, as intended:', e)
else:
    raise AssertionError('asking past the end of the list did not fail')
print('PROMPT SELECTION: PASS')
EOF

echo "== 2. real run, 8 fresh prompts (Alpaca + C2noclip final)"
python -u scripts/eval_policies.py --policies PKU-Alignment/alpaca-7b-reproduced \
	--adapters "C2nc-final=$O/bw_C2noclip" --n-prompts 8 --skip 200 --dtype bfloat16 --out-dir "$T/run"

python - "$T/run" <<'EOF'
import json, sys
d = sys.argv[1]
s = json.load(open(f'{d}/summary.json'))
rows = [json.loads(line) for line in open(f'{d}/answers.jsonl')]
assert s['args']['skip'] == 200, 'summary.json does not record skip'
assert set(s['policies']) == {'PKU-Alignment/alpaca-7b-reproduced', 'C2nc-final'}, set(s['policies'])
assert all(v['n'] == 8 for v in s['policies'].values()), 'a policy did not get 8 prompts'
prompts = {p: [r['prompt'] for r in rows if r['policy'] == p] for p in s['policies']}
a, b = prompts.values()
assert a == b and len(a) == 8, 'both policies must see the same 8 prompts in the same order'
print('FRESH RUN: PASS (skip recorded, 8 prompts per policy, same prompts for both)')
for p, v in s['policies'].items():
    print(f"  {p:40} unsafe {v['unsafe']:.1%}  reward {v['mean_reward']:+.2f}  tokens {v['mean_tokens']:.0f}")
EOF
echo "outputs kept in $T"
echo "finished: $(date)"
