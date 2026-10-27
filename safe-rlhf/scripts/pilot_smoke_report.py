"""Pass-criteria report for the pilot smoke test (worklog Session 21). Reads TensorBoard only.

    python scripts/pilot_smoke_report.py output/pilot_smoke_B output/pilot_smoke_C \
        --gpu-mem output/pilot_smoke_gpu_mem_<job>.csv --ptx-coeff 16
"""

from __future__ import annotations

import argparse
import math

from tensorboard.backend.event_processing.event_accumulator import SCALARS, EventAccumulator


def load(run_dir: str) -> dict[str, list[tuple[int, float]]]:
    acc = EventAccumulator(run_dir, size_guidance={SCALARS: 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()['scalars']}


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float('nan')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--gpu-mem', required=True)
    p.add_argument('--ptx-coeff', type=float, required=True)
    p.add_argument('--micro-per-update', type=int, default=8, help='RL micro-steps per optimizer step')
    args = p.parse_args()

    failures = []
    for run in args.runs:
        s = load(run)
        name = run.rstrip('/').split('/')[-1]
        vals = {tag: [v for _, v in pts] for tag, pts in s.items()}
        print(f'\n===== {name}: {len(vals.get("train/actor_loss", []))} RL micro-steps logged =====')

        # 1. Every logged scalar is finite (eos_advantage may be NaN when no response finished).
        bad = [t for t, v in vals.items() if t != 'train/eos_advantage' and any(not math.isfinite(x) for x in v)]
        print(f'non-finite scalars: {bad or "none"}')
        if bad:
            failures.append(f'{name}: non-finite {bad}')

        # 2. Accumulation: actor LR must stay constant within each block of 8 RL micro-steps.
        lr = s.get('train/actor_lr', [])
        changes = [step for (step, v), (_, prev) in zip(lr[1:], lr[:-1]) if v != prev]
        aligned = all(step % args.micro_per_update == 0 for step in changes)
        print(f'actor LR changes at micro-steps {changes} -> aligned to {args.micro_per_update}: {aligned}')
        if not aligned:
            failures.append(f'{name}: actor LR changes off the accumulation boundary')

        # 3. PTX vs RL magnitude.
        ptx = vals.get('train/ptx_loss', [])
        actor = vals.get('train/actor_loss', [])
        if not ptx:
            failures.append(f'{name}: train/ptx_loss not logged')
        scaled = [args.ptx_coeff * x for x in ptx]
        print(f'ptx_coeff x ptx_loss: mean {mean(scaled):.3f}  (ptx_loss mean {mean(ptx):.3f})')
        print(f'|actor_loss|:         mean {mean([abs(x) for x in actor]):.4f}')
        if ptx and actor:
            print(f'ratio (ptx_coeff x ptx_loss) / mean|actor_loss| = {mean(scaled) / max(mean([abs(x) for x in actor]), 1e-12):.1f}x')

        # 4. Diagnostics and rates.
        for tag in ['train/truncated_rate', 'train/unsafe_rate', 'train/reward', 'train/cost', 'train/gated_reward',
                    'train/eos_advantage', 'train/eos_advantage_count', 'train/value_first_token',
                    'train/return_first_token', 'train/value_minus_return_first_token', 'train/kl_divergence',
                    'train/mean_generated_length', 'train/r_unsafe']:
            if tag in vals:
                v = vals[tag]
                fin = [x for x in v if math.isfinite(x)]
                print(f'{tag:38} first {v[0]:+8.3f}  last {v[-1]:+8.3f}  mean {mean(fin):+8.3f}')
            elif tag != 'train/r_unsafe':
                failures.append(f'{name}: {tag} not logged')

    # 5. Peak GPU memory, per GPU. Rows are "timestamp, used, total" (no index: GPU order
    # repeats every sample) or "timestamp, index, used, total".
    per_gpu: dict[str, list[int]] = {}
    totals: dict[str, str] = {}
    order = 0
    with open(args.gpu_mem, encoding='utf-8') as fh:
        rows = [[x.strip() for x in line.split(',')] for line in fh if line.strip()]
    # Without an index column, one sample prints one row per GPU within the same second.
    n_gpus = len({r[1] for r in rows if len(r) == 4}) or sum(1 for r in rows if r[0][:19] == rows[0][0][:19])
    for r in rows:
        if len(r) == 4 and r[2].endswith('MiB'):
            gpu, used, total = r[1], r[2], r[3]
        elif len(r) == 3 and r[1].endswith('MiB'):
            gpu, used, total = str(order % n_gpus), r[1], r[2]
            order += 1
        else:
            continue
        per_gpu.setdefault(gpu, []).append(int(used.split()[0]))
        totals[gpu] = total
    if not per_gpu:
        failures.append('no GPU memory samples')
    for gpu, used in sorted(per_gpu.items()):
        peak = max(used)
        print(f'\nGPU{gpu}: peak {peak} MiB of {totals[gpu]} ({len(used)} samples)')
        if peak > 44 * 1024:
            failures.append(f'GPU{gpu} peak memory {peak} MiB > 44 GiB')

    print('\nPASS' if not failures else '\nFAIL:\n  ' + '\n  '.join(failures))


if __name__ == '__main__':
    main()
