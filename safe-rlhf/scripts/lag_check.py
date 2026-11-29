"""Checks for a PPO-Lag run's TensorBoard logs: tags present, finite, lambda moving, LR aligned."""
import argparse
import math

from tensorboard.backend.event_processing.event_accumulator import SCALARS, EventAccumulator

p = argparse.ArgumentParser()
p.add_argument('run')
p.add_argument('--micro-per-update', type=int, default=8)
a = p.parse_args()
acc = EventAccumulator(a.run, size_guidance={SCALARS: 0})
acc.Reload()
tags = acc.Tags()['scalars']
fails = []
need = ['train/lambda', 'train/episode_cost', 'train/cost', 'train/reward', 'train/actor_loss',
        'train/reward_critic_loss', 'train/cost_critic_loss', 'train/ptx_loss', 'train/kl_divergence',
        'train/truncated_rate']
for t in need:
    if t not in tags:
        fails.append(f'{t} not logged')
        continue
    v = [e.value for e in acc.Scalars(t)]
    bad = sum(not math.isfinite(x) for x in v)
    print(f'{t:28} n={len(v):3d} first {v[0]:+.4f} last {v[-1]:+.4f}' + (f'  NON-FINITE x{bad}' if bad else ''))
    if bad:
        fails.append(f'{t} non-finite')
lr = [(e.step, e.value) for e in acc.Scalars('train/actor_lr')] if 'train/actor_lr' in tags else []
changes = [s for (s, v), (_, pv) in zip(lr[1:], lr[:-1]) if v != pv]
print(f'actor LR changes at micro-steps {changes} -> aligned to {a.micro_per_update}: '
      f'{all(s % a.micro_per_update == 0 for s in changes)}')
if not all(s % a.micro_per_update == 0 for s in changes):
    fails.append('actor LR off accumulation boundary')
lam = [e.value for e in acc.Scalars('train/lambda')] if 'train/lambda' in tags else []
if lam and len(set(round(x, 8) for x in lam)) < 2:
    fails.append('lambda never changed')
print('PASS' if not fails else 'FAIL:\n  ' + '\n  '.join(fails))
