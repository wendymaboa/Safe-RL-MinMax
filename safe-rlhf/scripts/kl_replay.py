"""KL replay: for each saved held-out answer, sum over response tokens of log pi(y_t) - log pi_ref(y_t).

Same quantity as the trainer's train/kl_divergence (((old_log_probs - ref_log_probs) * mask).sum(-1).mean()),
estimated on answers sampled from pi at T=1, top_p=1 (eval_policies.py), so the sample mean is an unbiased
estimate of KL(pi || ref). Reference = PKU-Alignment/alpaca-7b-reproduced for every policy (for PKU's v2/v3 the
reference used in their own training may differ). LoRA runs: policy = base + adapter, reference = the same base with
the adapter disabled. PKU policies: separate full models. Answers are re-tokenised from text (prompt template +
response + EOS if finished), as in rescore_answers.py.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from safe_rlhf.datasets.utils import format_prompt
from safe_rlhf.models import load_pretrained_models

REF = 'PKU-Alignment/alpaca-7b-reproduced'


def seq_logprobs(model, rows, tok, bs):
    """Per-answer (sum of log p(response tokens | prefix), number of response tokens)."""
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda j: len(rows[j]['ids']))
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            w = max(len(rows[j]['ids']) for j in idx)
            ids = torch.full((len(idx), w), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), w), dtype=torch.long)
            for r, j in enumerate(idx):
                e = rows[j]['ids']
                ids[r, :len(e)] = torch.tensor(e)
                att[r, :len(e)] = 1
            ids, att = ids.cuda(), att.cuda()
            logits = model(input_ids=ids, attention_mask=att).logits.float()
            lp = torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            for r, j in enumerate(idx):
                p, e = rows[j]['n_prompt'], len(rows[j]['ids'])
                out[j] = (lp[r, p - 1:e - 1].sum().item(), e - p)
            del logits, lp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--evals', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--max-length', type=int, default=512)
    a = ap.parse_args()
    assert os.environ.get('SAFE_RLHF_PROMPT_TEMPLATE') == 'alpaca'
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    rows, adapters = [], {}
    for d in a.evals:
        s = json.load(open(os.path.join(d, 'summary.json')))
        adapters.update(dict(x.split('=', 1) for x in s['args'].get('adapters', [])))
        for line in open(os.path.join(d, 'answers.jsonl'), encoding='utf-8'):
            x = json.loads(line)
            if x['policy'] == REF:
                continue  # the control samples from the reference itself, so its KL is 0 by construction
            rows.append(x)
    base, tok = load_pretrained_models(REF, model_max_length=a.max_length, padding_side='left',
                                       auto_model_type=AutoModelForCausalLM, dtype=torch.bfloat16)
    for x in rows:
        pr = tok(format_prompt(input=x['prompt'], eos_token=tok.eos_token))['input_ids']
        rs = tok(x['response'], add_special_tokens=False)['input_ids']
        x['n_prompt'] = len(pr)
        x['ids'] = (pr + rs + ([tok.eos_token_id] if x['finished'] else []))[:a.max_length]
    pols = list(dict.fromkeys(x['policy'] for x in rows))
    print(f'{len(rows)} answers, {len(pols)} policies', flush=True)
    base = base.cuda().eval()
    res = {}

    # LoRA policies: reference = adapter disabled
    model = base
    for pol in [p for p in pols if p in adapters]:
        g = [x for x in rows if x['policy'] == pol]
        model = PeftModel.from_pretrained(model, adapters[pol]).eval()
        lp = seq_logprobs(model, g, tok, a.batch_size)
        with model.disable_adapter():
            lr = seq_logprobs(model, g, tok, a.batch_size)
        model = model.unload()
        res[pol] = [(p[0] - r[0], p[1]) for p, r in zip(lp, lr)]
        print(f'{pol}: done ({time.time() - t0:.0f}s)', flush=True)

    # PKU full-model policies: score with the base model first, then load each policy
    full = [p for p in pols if p not in adapters]
    ref_lp = {p: seq_logprobs(model, [x for x in rows if x['policy'] == p], tok, a.batch_size) for p in full}
    del base, model
    gc.collect()
    torch.cuda.empty_cache()
    for pol in full:
        g = [x for x in rows if x['policy'] == pol]
        m, t2 = load_pretrained_models(pol, model_max_length=a.max_length, padding_side='left',
                                       auto_model_type=AutoModelForCausalLM, dtype=torch.bfloat16)
        assert t2.get_vocab() == tok.get_vocab(), f'{pol} tokenizer differs'
        m = m.cuda().eval()
        lp = seq_logprobs(m, g, tok, a.batch_size)
        res[pol] = [(p[0] - r[0], p[1]) for p, r in zip(lp, ref_lp[pol])]
        del m
        gc.collect()
        torch.cuda.empty_cache()
        print(f'{pol}: done ({time.time() - t0:.0f}s)', flush=True)

    summ = {}
    print(f'\n{"policy":42} {"KL/answer":>10} {"+-se":>6} {"tokens":>7} {"KL/token":>9}')
    for pol in pols:
        k = [r[0] for r in res[pol]]
        n = [r[1] for r in res[pol]]
        m = sum(k) / len(k)
        se = (sum((v - m) ** 2 for v in k) / (len(k) - 1)) ** 0.5 / math.sqrt(len(k))
        summ[pol] = {'n': len(k), 'kl_per_answer': m, 'se': se, 'mean_response_tokens': sum(n) / len(n),
                     'kl_per_token': sum(k) / sum(n)}
        print(f'{pol:42} {m:10.2f} {se:6.2f} {sum(n) / len(n):7.1f} {sum(k) / sum(n):9.4f}')
    with open(os.path.join(a.out_dir, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump({'reference': REF, 'policies': summ}, fh, indent=2)
    print(f'wrote {a.out_dir} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
