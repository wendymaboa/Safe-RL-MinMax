"""Per-decile means of training scalars for stage5 runs A-E. Read-only."""
import csv, glob, math, os, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS

ROOT = os.path.expanduser('~/Safe-RL-MinMax/output')
OUT = sys.argv[1]
WANT = ['train/reward', 'train/gated_reward', 'train/cost', 'train/unsafe_rate', 'train/r_unsafe',
        'train/reward_value', 'train/reward_return', 'train/reward_advantage',
        'train/reward_critic_loss', 'train/kl_divergence', 'train/reward_with_kl_penalty',
        'train/mean_generated_length', 'train/actor_loss']
rows = []
for run in 'ABCDE':
    d = f'{ROOT}/stage5_run{run}'
    acc = EventAccumulator(d, size_guidance={SCALARS: 0}); acc.Reload()
    tags = sorted(acc.Tags()['scalars'])
    print(f'== run{run} tags: {tags}')
    for tag in tags:
        ev = acc.Scalars(tag)
        if not ev: continue
        smax = max(e.step for e in ev); smin = min(e.step for e in ev)
        bins = [[] for _ in range(10)]
        for e in ev:
            b = min(9, int(10 * (e.step - smin) / max(1, smax - smin + 1)))
            if math.isfinite(e.value): bins[b].append(e.value)
        means = [sum(b) / len(b) if b else float('nan') for b in bins]
        rows.append([run, tag, len(ev), smin, smax] + [f'{m:.4g}' for m in means])
with open(OUT + '.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['run', 'tag', 'n', 'step_min', 'step_max'] + [f'd{i}' for i in range(1, 11)])
    w.writerows(rows)
with open(OUT + '.md', 'w') as f:
    for tag in WANT + sorted({r[1] for r in rows} - set(WANT)):
        sel = [r for r in rows if r[1] == tag]
        if not sel: continue
        f.write(f'\n### `{tag}`\n\n| run | n | ' + ' | '.join(f'd{i}' for i in range(1, 11)) + ' |\n')
        f.write('|---|---|' + '---|' * 10 + '\n')
        for r in sel: f.write(f'| {r[0]} | {r[2]} | ' + ' | '.join(r[5:]) + ' |\n')
print('wrote', OUT)
