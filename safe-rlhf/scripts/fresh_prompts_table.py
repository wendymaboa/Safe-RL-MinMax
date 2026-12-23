"""Table for the fresh-prompt test (scripts/fresh-prompts.sbatch).

Reads <dir>/skip0/summary.json and <dir>/skip200/summary.json (written by eval_policies.py) and prints,
per slice, unsafe %, reward, tokens and cut-off %, each as mean +- SD over training seeds, then the
changes between slices and the gap between two variants. Labels `X`, `X_s1`, `X_s2` are grouped as one
variant X (training seeds 42, 1, 2). Alpaca-7B is one run per slice (no SD).

It never decides anything for you. The tie / lucky-pick rules are applied only if you pass the
thresholds, so write them down (vault Notes/Decisions.md) before you run it with them:

    python scripts/fresh_prompts_table.py --dir ~/Safe-RL-MinMax/output/fresh_prompts
    python scripts/fresh_prompts_table.py --dir ... --tie 2 --lucky 3 --stable 1

SD is the sample SD over seeds (n - 1). With 3 seeds it is itself very noisy. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys

# (summary.json key, column name, scale to display units, format)
METRICS = [
    ('unsafe', 'unsafe %', 100.0, '{:.1f}'),
    ('mean_reward', 'reward', 1.0, '{:+.2f}'),
    ('mean_tokens', 'tokens', 1.0, '{:.0f}'),
    ('cut_off_rate', 'cut-off %', 100.0, '{:.1f}'),
]
ORDER = ['Alpaca-7B', 'B50', 'C2noclip']
PASSES = [('skip200', 'fresh prompts (--skip 200)'), ('skip0', 'original 200 prompts (--skip 0), same GPU type')]


def family(label: str) -> str:
    if 'alpaca-7b-reproduced' in label:
        return 'Alpaca-7B'
    return re.sub(r'_s\d+$', '', label)


def mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else None)


def fmt(values: list[float], scale: float, pattern: str) -> str:
    m, sd = mean_sd([v * scale for v in values])
    return pattern.format(m) + (f' ± {pattern.format(sd).lstrip("+")}' if sd is not None else '')


def load_pass(directory: str) -> dict | None:
    path = os.path.join(directory, 'summary.json')
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        summary = json.load(f)
    groups: dict[str, list[dict]] = {}
    for label, row in summary['policies'].items():
        groups.setdefault(family(label), []).append({'label': label, **row})
    prompts = set()
    answers = os.path.join(directory, 'answers.jsonl')
    if os.path.exists(answers):
        with open(answers, encoding='utf-8') as f:
            prompts = {json.loads(line)['prompt'] for line in f}
    return {'args': summary['args'], 'groups': groups, 'prompts': prompts}


def ordered(names: list[str]) -> list[str]:
    return [n for n in ORDER if n in names] + sorted(n for n in names if n not in ORDER)


def table(data: dict) -> str:
    head = ['policy', 'runs'] + [m[1] for m in METRICS] + ['unsafe % per run']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|']
    for name in ordered(list(data['groups'])):
        rows = data['groups'][name]
        cells = [name, str(len(rows))]
        cells += [fmt([r[key] for r in rows], scale, pattern) for key, _, scale, pattern in METRICS]
        cells.append(', '.join(f'{r["unsafe"] * 100:.1f}' for r in rows))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def mean_unsafe(data: dict, name: str) -> float | None:
    rows = data['groups'].get(name)
    return statistics.fmean(r['unsafe'] * 100 for r in rows) if rows else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True, help='folder holding skip0/ and skip200/')
    p.add_argument('--a', default='C2noclip', help='the variant being tested')
    p.add_argument('--b', default='B50', help='the variant it is compared with')
    p.add_argument('--tie', type=float, help='tied if |mean unsafe gap| is below this many points')
    p.add_argument('--lucky', type=float, help='lucky pick if A is this many points worse on skip200 than skip0')
    p.add_argument('--stable', type=float, help='...while B changed by less than this many points')
    args = p.parse_args()

    data = {key: load_pass(os.path.join(os.path.expanduser(args.dir), key)) for key, _ in PASSES}
    if not any(data.values()):
        raise SystemExit(f'no summary.json under {args.dir}/skip200 or skip0 (job not finished?)')

    for key, title in PASSES:
        d = data[key]
        print(f'\n## {title}\n')
        if d is None:
            print('(not available yet)')
            continue
        print(table(d))
        a = d['args']
        print(f"\nn prompts per run: {a['n_prompts']}, skip {a['skip']}, seed {a['seed']}, dtype {a['dtype']}; "
              f"runs with n != {a['n_prompts']}: "
              f"{[r['label'] for g in d['groups'].values() for r in g if r['n'] != a['n_prompts']] or 'none'}")

    both = data['skip0'] is not None and data['skip200'] is not None
    if both:
        overlap = len(data['skip0']['prompts'] & data['skip200']['prompts'])
        print(f'\nprompts shared by the two slices: {overlap} (must be 0)')

    print('\n## Changes and gaps (points of mean unsafe rate)\n')
    if both:
        print('| policy | skip0 | skip200 | change (skip200 - skip0) |\n|---|---|---|---|')
        for name in ordered(list(data['skip200']['groups'])):
            u0, u2 = mean_unsafe(data['skip0'], name), mean_unsafe(data['skip200'], name)
            if u0 is not None and u2 is not None:
                print(f'| {name} | {u0:.1f} | {u2:.1f} | {u2 - u0:+.1f} |')
    for key, title in PASSES:
        d = data[key]
        if d is None:
            continue
        ua, ub = mean_unsafe(d, args.a), mean_unsafe(d, args.b)
        if ua is not None and ub is not None:
            print(f'\n{title}: {args.a} - {args.b} = {ua - ub:+.1f} points (a negative gap means {args.a} is safer)')

    if args.tie is None and args.lucky is None:
        return
    print('\n## Your rules (thresholds as you gave them)\n')
    for key, title in PASSES:
        d = data[key]
        ua, ub = (mean_unsafe(d, args.a), mean_unsafe(d, args.b)) if d else (None, None)
        if args.tie is not None and ua is not None and ub is not None:
            gap = abs(ua - ub)
            print(f'- tie, {title}: |gap| = {gap:.1f} vs {args.tie} -> {"TIED" if gap < args.tie else "NOT tied"}')
    if args.lucky is not None and both:
        ca = mean_unsafe(data['skip200'], args.a) - mean_unsafe(data['skip0'], args.a)
        cb = mean_unsafe(data['skip200'], args.b) - mean_unsafe(data['skip0'], args.b)
        worse = ca >= args.lucky
        stable = None if args.stable is None else abs(cb) < args.stable
        print(f'- lucky pick: {args.a} changed {ca:+.1f} (threshold {args.lucky}), {args.b} changed {cb:+.1f}'
              + ('' if stable is None else f' (stable below {args.stable})'))
        if not worse:
            print(f'  -> {args.a} did not get {args.lucky} or more points worse: pick NOT shown to be lucky')
        elif stable is None:
            print(f'  -> {args.a} got worse by the threshold; the {args.b} "stable" criterion is not set (--stable)')
        else:
            print('  -> ' + ('LUCKY PICK by your rule' if stable else
                             f'both changed: not luck by your rule; {args.b} moved too (harder prompts?)'))


if __name__ == '__main__':
    sys.exit(main())
