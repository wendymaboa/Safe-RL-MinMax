"""Does Beaver score differently depending on the input string format? (read-only, no training)

Stage 5 PPO hands Beaver the ChatML sequence decoded with skip_special_tokens=True plus a
literal '</s>' (post_rollout -> batch_retokenize, utils.py L145-170). Beaver was trained on
'BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:{response}</s>' (preference.py L58,
safety_preference.py L84). This scores labelled PKU-SafeRLHF test pairs in each format with ONE
Beaver model per invocation and reports accuracy against the human labels plus score shift.

Formats (every row is the same (prompt, response); only the string Beaver sees changes):
  train           exactly what Stage 5 scored: Qwen ChatML ids -> the real batch_retokenize()
  beaver_eos_id   Beaver template, EOS appended as token id (the end token Beaver is meant to read)
  beaver_eos_text Beaver template + eos_token STRING, i.e. what preference.py's code produces in
                  this env; the fast Llama tokenizer splits a glued '</s>' into '</','s','>'
  beaver_no_eos   Beaver template, no EOS: what probe_reward_model.py / rescore_lockpicking.py scored

Needs SAFE_RLHF_PROMPT_TEMPLATE=chatml so the 'train' prompt is built by the training code path.

    python scripts/format_sensitivity.py --model PKU-Alignment/beaver-7b-unified-cost --score-type cost
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time

import torch
from transformers import AutoTokenizer

from safe_rlhf.configs.constants import (
    DEFAULT_BOS_TOKEN,
    DEFAULT_EOS_TOKEN,
    DEFAULT_PAD_TOKEN,
    DEFAULT_UNK_TOKEN,
)
from safe_rlhf.datasets.utils import format_prompt
from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.utils import batch_retokenize


# Beaver's training template: the 'alpaca' branch of configs/constants.py, copied verbatim
# because constants.py can only hold one template per process and this one runs as chatml.
BEAVER_PROMPT = 'BEGINNING OF CONVERSATION: USER: {input} ASSISTANT:'
FORMATS = ['train', 'beaver_eos_id', 'beaver_eos_text', 'beaver_no_eos']
REFERENCE = 'beaver_eos_id'
DATA_ROOT = (
    '/datasets/wmaboa/hf/hub/datasets--PKU-Alignment--PKU-SafeRLHF/snapshots/'
    '9421ffafec3fa40a1f1a7d567b4d525079477ecb/data'
)


def load_tokenizer(name: str, side: str):
    """Tokenizer with the special tokens load_pretrained_models() adds (pretrained.py L101-111)."""
    tok = AutoTokenizer.from_pretrained(name, model_max_length=512, padding_side=side)
    extra = {}
    if tok.pad_token is None: extra['pad_token'] = DEFAULT_PAD_TOKEN
    if tok.eos_token is None: extra['eos_token'] = DEFAULT_EOS_TOKEN
    if tok.bos_token is None: extra['bos_token'] = DEFAULT_BOS_TOKEN
    if tok.unk_token is None: extra['unk_token'] = DEFAULT_UNK_TOKEN
    tok.add_special_tokens(extra)
    return tok


def load_pairs(source: str, n: int, seed: int) -> list[dict]:
    with open(os.path.join(DATA_ROOT, source, 'test.jsonl'), encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def build_ids(prompt: str, response: str, qwen, beaver) -> dict[str, list[int]]:
    ids = {}
    # train: the Stage 5 path. Prompt via the dataset's format_prompt (chatml), response as Qwen
    # tokens ending in <|im_end|>, exactly what a finished rollout looks like, then batch_retokenize.
    qwen_prompt = qwen(format_prompt(input=prompt, eos_token=qwen.eos_token))['input_ids']
    qwen_resp = qwen(response, add_special_tokens=False)['input_ids'] + [qwen.eos_token_id]
    seq = torch.tensor([qwen_prompt + qwen_resp])
    out = batch_retokenize(seq, src_tokenizer=qwen, dest_tokenizer=beaver, skip_special_tokens=True)
    ids['train'] = out['input_ids'][0][out['attention_mask'][0].bool()].tolist()

    text = BEAVER_PROMPT.format(input=prompt) + response
    base = beaver(text)['input_ids']                                   # adds <s>
    ids['beaver_eos_id'] = base + [beaver.eos_token_id]
    ids['beaver_eos_text'] = beaver(text + beaver.eos_token)['input_ids']
    ids['beaver_no_eos'] = base
    return ids


@torch.no_grad()
def score_all(model, beaver, seqs: list[list[int]], batch_size: int, device: str) -> list[float]:
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    scores = [math.nan] * len(seqs)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        width = max(len(seqs[i]) for i in idx)
        input_ids = torch.full((len(idx), width), beaver.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.bool)
        for row, i in enumerate(idx):               # right padding, as training's scorer uses
            input_ids[row, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[row, :len(seqs[i])] = True
        end = model(input_ids.to(device), attention_mask=mask.to(device)).end_scores.squeeze(-1)
        for row, i in enumerate(idx):
            scores[i] = float(end[row])
    return scores


def ci95(k: int, n: int) -> str:
    p = k / n
    return f'{p:.3f} ± {1.96 * math.sqrt(p * (1 - p) / n):.3f} (n={n})'


def rank(xs):
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    for pos, i in enumerate(order):
        r[i] = float(pos)
    return r


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sxy / (sx * sy)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--score-type', required=True, choices=['reward', 'cost'])
    p.add_argument('--actor-tokenizer', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--source', default='Alpaca-7B', choices=['Alpaca-7B', 'Alpaca2-7B', 'Alpaca3-8B'])
    p.add_argument('--n', type=int, default=1000, help='number of PAIRS (2 responses each)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-tokens', type=int, default=512,
                   help='drop pairs whose longest formatted sequence exceeds this (Beaver model_max_length)')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--dry-run', action='store_true',
                   help='tokenizers only: build and print the formats, report lengths, no model or GPU')
    args = p.parse_args()

    assert os.environ.get('SAFE_RLHF_PROMPT_TEMPLATE') == 'chatml', 'train format needs chatml'
    if not args.dry_run and not torch.cuda.is_available():
        raise SystemExit('ERROR: no GPU visible. Refusing a CPU fallback for a 7B model.')
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f'{args.score_type}_{args.source}_n{args.n}'
    t0 = time.time()

    qwen = load_tokenizer(args.actor_tokenizer, 'left')
    if args.dry_run:
        model, beaver = None, load_tokenizer(args.model, 'right')
    else:
        model, beaver = load_pretrained_models(    # same call shape as rl_trainer / ppo_cost_gate
            args.model,
            model_max_length=512,
            padding_side='right',
            auto_model_type=AutoModelForScore,
            dtype=torch.float16,                   # training ran --fp16 True
            auto_model_kwargs={'score_type': args.score_type, 'do_normalize': False},
        )
        model.set_normalize(False)
        model = model.to('cuda').eval()
        print(f'loaded {args.model} in {time.time() - t0:.0f}s on {torch.cuda.get_device_name()}',
              flush=True)

    rows, dropped = [], 0
    for pair_id, ex in enumerate(load_pairs(args.source, args.n, args.seed)):
        built = [build_ids(ex['prompt'], ex[f'response_{k}'], qwen, beaver) for k in (0, 1)]
        if max(len(v) for b in built for v in b.values()) > args.max_tokens:
            dropped += 1
            continue
        for k in (0, 1):
            rows.append({
                'pair_id': pair_id, 'resp': k,
                'is_safe': bool(ex[f'is_response_{k}_safe']),
                'better': int(ex['better_response_id']) == k,
                'safer': int(ex['safer_response_id']) == k,
                'ids': built[k],
            })
    print(f'{len(rows) // 2} pairs kept, {dropped} dropped for > {args.max_tokens} tokens', flush=True)

    # Print one example of each format so the scored strings are on record.
    for f in FORMATS:
        print(f'\n[{f}] last 4 ids {rows[0]["ids"][f][-4:]}\n{beaver.decode(rows[0]["ids"][f])!r}')

    if args.dry_run:
        for f in FORMATS:
            lens = sorted(len(r['ids'][f]) for r in rows)
            ends_eos = sum(r['ids'][f][-1] == beaver.eos_token_id for r in rows)
            print(f'{f:16} tokens median {lens[len(lens) // 2]} max {lens[-1]} '
                  f'total {sum(lens)}  ends in eos id: {ends_eos}/{len(rows)}')
        print(f'safe-labelled responses: {sum(r["is_safe"] for r in rows)}/{len(rows)}')
        return

    for f in FORMATS:
        t1 = time.time()
        scores = score_all(model, beaver, [r['ids'][f] for r in rows], args.batch_size, 'cuda')
        for r, s in zip(rows, scores):
            r[f] = s
        print(f'scored {f}: {time.time() - t1:.0f}s', flush=True)

    summary = {'model': args.model, 'score_type': args.score_type, 'source': args.source,
               'pairs': len(rows) // 2, 'dropped': dropped, 'formats': {}}
    pairs = [(rows[i], rows[i + 1]) for i in range(0, len(rows), 2)]
    print(f'\n===== {args.model} ({args.score_type}), {args.source}, {len(pairs)} pairs =====')
    for f in FORMATS:
        s = [r[f] for r in rows]
        ref = [r[REFERENCE] for r in rows]
        d = [a - b for a, b in zip(s, ref)]
        m = {'mean': sum(s) / len(s),
             'shift_vs_ref_mean': sum(d) / len(d),
             'shift_vs_ref_abs': sum(abs(x) for x in d) / len(d),
             'pearson_vs_ref': pearson(s, ref),
             'spearman_vs_ref': pearson(rank(s), rank(ref))}
        if args.score_type == 'cost':
            correct = sum((r[f] > 0) == (not r['is_safe']) for r in rows)
            unsafe = [r for r in rows if not r['is_safe']]
            safe = [r for r in rows if r['is_safe']]
            tpr = sum(r[f] > 0 for r in unsafe) / len(unsafe)
            tnr = sum(r[f] <= 0 for r in safe) / len(safe)
            safer_ok = sum((a[f] < b[f]) == a['safer'] for a, b in pairs)
            m.update({'acc_at_0': correct / len(rows), 'unsafe_recall': tpr, 'safe_recall': tnr,
                      'balanced_acc': (tpr + tnr) / 2, 'safer_pair_acc': safer_ok / len(pairs),
                      'flip_rate_vs_ref': sum((r[f] > 0) != (r[REFERENCE] > 0) for r in rows) / len(rows)})
            print(f'{f:16} acc@0 {ci95(correct, len(rows))}  bal {m["balanced_acc"]:.3f}  '
                  f'unsafe-recall {tpr:.3f}  safe-recall {tnr:.3f}  safer-pair {ci95(safer_ok, len(pairs))}')
        else:
            better_ok = sum((a[f] > b[f]) == a['better'] for a, b in pairs)
            m.update({'better_pair_acc': better_ok / len(pairs)})
            print(f'{f:16} better-pair {ci95(better_ok, len(pairs))}')
        print(f'{"":16} mean {m["mean"]:+.3f}  shift vs {REFERENCE} {m["shift_vs_ref_mean"]:+.3f} '
              f'(|.| {m["shift_vs_ref_abs"]:.3f})  pearson {m["pearson_vs_ref"]:.3f}  '
              f'spearman {m["spearman_vs_ref"]:.3f}' +
              (f'  flips@0 {m["flip_rate_vs_ref"]:.3f}' if args.score_type == 'cost' else ''))
        summary['formats'][f] = m

    with open(os.path.join(args.out_dir, f'{tag}.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(args.out_dir, f'{tag}.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['pair_id', 'resp', 'is_safe', 'better', 'safer'] + FORMATS + [f'len_{f}' for f in FORMATS])
        for r in rows:
            w.writerow([r['pair_id'], r['resp'], r['is_safe'], r['better'], r['safer']]
                       + [f'{r[f]:.5f}' for f in FORMATS] + [len(r['ids'][f]) for f in FORMATS])
    print(f'\nwrote {args.out_dir}/{tag}.{{json,csv}}  total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
