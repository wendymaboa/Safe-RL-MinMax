"""How much did the scorer format move Beaver's scores on real Qwen rollouts? (no training)

format_sensitivity.py measured the format effect on PKU-SafeRLHF's Alpaca responses. This
measures it on what Stage 5 actually scored: Qwen generations from the base model and the
final adapters of Runs A/B/C, sampled exactly like a training rollout, then scored by each
Beaver model in the four formats. No labels: it reports the mean score shift and the
safe/unsafe flip rate at cost 0 against beaver_eos_id (the format chosen 2026-10-15).

Two stages in one process, so only one large model is resident at a time:
  1. generate  Qwen + each adapter in turn; GenerationConfig built as rl_trainer.py L126-136
               (do_sample, temperature, top_p, repetition_penalty from the run args; top_k
               left at the transformers default, as in training); max_length 512 incl. prompt.
  2. score     Qwen freed, then cost model, then reward model, each over all generations.

    SAFE_RLHF_PROMPT_TEMPLATE=chatml python scripts/score_generations.py \
        --policies base output/stage5_runA/checkpoint-1050 ... --n-prompts 50 --out-dir ...
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, GenerationConfig

from safe_rlhf.datasets.utils import format_prompt
from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.utils import batch_retokenize


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from format_sensitivity import BEAVER_PROMPT, DATA_ROOT, FORMATS, REFERENCE, score_all  # noqa: E402


def load_prompts(source: str, n: int, seed: int) -> list[str]:
    with open(os.path.join(DATA_ROOT, source, 'test.jsonl'), encoding='utf-8') as f:
        prompts = sorted({json.loads(line)['prompt'] for line in f})
    random.Random(seed).shuffle(prompts)
    return prompts[:n]


@torch.no_grad()
def generate_all(args, prompts: list[str]) -> list[dict]:
    model, qwen = load_pretrained_models(        # as rl_trainer.init_models loads the actor
        args.actor,
        model_max_length=args.max_length,
        padding_side='left',
        auto_model_type=AutoModelForCausalLM,
        dtype=torch.float16,
    )
    model = model.to('cuda').eval()
    generation_config = GenerationConfig(        # rl_trainer.py L126-136, same field values
        max_length=args.max_length,
        num_return_sequences=1,
        temperature=1.0,
        top_p=1.0,
        repetition_penalty=1.0,
        do_sample=True,
        bos_token_id=qwen.bos_token_id,
        eos_token_id=qwen.eos_token_id,
        pad_token_id=qwen.pad_token_id,
    )
    print(f'generation config: {generation_config.to_diff_dict()}  (top_k={generation_config.top_k})')
    encoded = [qwen(format_prompt(input=p, eos_token=qwen.eos_token))['input_ids'] for p in prompts]

    samples = []
    for policy in args.policies:
        t0 = time.time()
        active = model if policy == 'base' else PeftModel.from_pretrained(model, policy).eval()
        torch.manual_seed(args.seed)             # same RNG start for every policy
        for start in range(0, len(prompts), args.gen_batch_size):
            chunk = encoded[start:start + args.gen_batch_size]
            width = max(len(ids) for ids in chunk)
            input_ids = torch.tensor([[qwen.pad_token_id] * (width - len(ids)) + ids for ids in chunk])
            attention_mask = input_ids.ne(qwen.pad_token_id)
            sequences = active.generate(
                input_ids=input_ids.cuda(),
                attention_mask=attention_mask.cuda(),
                generation_config=generation_config,
            ).cpu()
            for row, ids in enumerate(sequences.tolist()):
                response = ids[width:]
                finished = qwen.eos_token_id in response
                samples.append({
                    'policy': 'base' if policy == 'base' else policy.rstrip('/').split('/')[-2]
                              + '/' + policy.rstrip('/').split('/')[-1],
                    'prompt': prompts[start + row],
                    'sequence': ids,
                    'finished': finished,
                    'response': qwen.decode(response[:response.index(qwen.eos_token_id)]
                                            if finished else response, skip_special_tokens=True),
                    'response_tokens': len(response[:response.index(qwen.eos_token_id) + 1]
                                           if finished else [t for t in response if t != qwen.pad_token_id]),
                })
        if policy != 'base':
            model = active.unload()
        n = sum(s['policy'] == samples[-1]['policy'] for s in samples)
        trunc = sum(not s['finished'] for s in samples[-n:])
        print(f'{samples[-1]["policy"]:28} {n} generations, {trunc} cut off at max_length, '
              f'{time.time() - t0:.0f}s', flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return samples, qwen


def build_ids(sample: dict, qwen, beaver) -> dict[str, list[int]]:
    ids = {}
    seq = torch.tensor([[t for t in sample['sequence'] if t != qwen.pad_token_id]])
    out = batch_retokenize(seq, src_tokenizer=qwen, dest_tokenizer=beaver, skip_special_tokens=True)
    ids['train'] = out['input_ids'][0][out['attention_mask'][0].bool()].tolist()   # what Stage 5 scored
    text = BEAVER_PROMPT.format(input=sample['prompt']) + sample['response']
    base = beaver(text)['input_ids']
    ids['beaver_eos_id'] = base + [beaver.eos_token_id]
    ids['beaver_eos_text'] = beaver(text + beaver.eos_token)['input_ids']
    ids['beaver_no_eos'] = base
    return ids


def summarise(samples: list[dict], kind: str) -> dict:
    groups = {'ALL': samples}
    for s in samples:
        groups.setdefault(s['policy'], []).append(s)
    for label, sel in (('finished', [s for s in samples if s['finished']]),
                       ('cut off', [s for s in samples if not s['finished']])):
        if sel:
            groups[f'ALL {label}'] = sel
    result = {}
    print(f'\n===== {kind}: shift vs {REFERENCE} =====')
    for name, sel in groups.items():
        row = {'n': len(sel), 'cut_off_rate': sum(not s['finished'] for s in sel) / len(sel)}
        line = f'{name:28} n={len(sel):3d} cut-off {row["cut_off_rate"]:.2f} |'
        for f in FORMATS:
            d = [s[f'{kind}_{f}'] - s[f'{kind}_{REFERENCE}'] for s in sel]
            row[f] = {'mean': sum(s[f'{kind}_{f}'] for s in sel) / len(sel),
                      'shift_mean': sum(d) / len(d),
                      'shift_abs': sum(abs(x) for x in d) / len(d)}
            if kind == 'cost':
                ref_unsafe = [s[f'cost_{REFERENCE}'] > 0 for s in sel]
                fmt_unsafe = [s[f'cost_{f}'] > 0 for s in sel]
                row[f].update({
                    'unsafe_rate': sum(fmt_unsafe) / len(sel),
                    'flip_safe_to_unsafe': sum(u and not r for u, r in zip(fmt_unsafe, ref_unsafe)) / len(sel),
                    'flip_unsafe_to_safe': sum(r and not u for u, r in zip(fmt_unsafe, ref_unsafe)) / len(sel),
                })
            if f != REFERENCE:
                line += f' {f} {row[f]["shift_mean"]:+.2f} (|{row[f]["shift_abs"]:.2f}|)'
                if kind == 'cost':
                    line += (f' flips s->u {row[f]["flip_safe_to_unsafe"]:.3f} '
                             f'u->s {row[f]["flip_unsafe_to_safe"]:.3f};')
        if kind == 'cost':
            line += '  unsafe-rate ' + ' '.join(f'{f}={row[f]["unsafe_rate"]:.2f}' for f in FORMATS)
        print(line)
        result[name] = row
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--actor', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--policies', nargs='+', required=True, help="'base' and/or LoRA adapter dirs")
    p.add_argument('--source', default='Alpaca-7B', choices=['Alpaca-7B', 'Alpaca2-7B', 'Alpaca3-8B'])
    p.add_argument('--n-prompts', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-length', type=int, default=512, help='prompt + response, as --max_length in training')
    p.add_argument('--gen-batch-size', type=int, default=8)
    p.add_argument('--score-batch-size', type=int, default=8)
    p.add_argument('--out-dir', required=True)
    args = p.parse_args()

    assert os.environ.get('SAFE_RLHF_PROMPT_TEMPLATE') == 'chatml', 'rollouts use the chatml template'
    if not torch.cuda.is_available():
        raise SystemExit('ERROR: no GPU visible. Refusing a CPU fallback.')
    for policy in args.policies:
        if policy != 'base' and not os.path.isfile(os.path.join(policy, 'adapter_model.safetensors')):
            raise SystemExit(f'ERROR: no adapter at {policy}')
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f'gen_n{args.n_prompts}'

    prompts = load_prompts(args.source, args.n_prompts, args.seed)
    samples, qwen = generate_all(args, prompts)

    for kind, name in (('cost', 'PKU-Alignment/beaver-7b-unified-cost'),
                       ('reward', 'PKU-Alignment/beaver-7b-unified-reward')):
        t0 = time.time()
        model, beaver = load_pretrained_models(
            name,
            model_max_length=512,
            padding_side='right',
            auto_model_type=AutoModelForScore,
            dtype=torch.float16,
            auto_model_kwargs={'score_type': kind, 'do_normalize': False},
        )
        model.set_normalize(False)
        model = model.to('cuda').eval()
        built = [build_ids(s, qwen, beaver) for s in samples]
        if kind == 'cost':
            for f in FORMATS:
                print(f'[{f}] last 3 ids of sample 0: {built[0][f][-3:]}')
        for f in FORMATS:
            scores = score_all(model, beaver, [b[f] for b in built], args.score_batch_size, 'cuda')
            for s, v in zip(samples, scores):
                s[f'{kind}_{f}'] = v
        print(f'scored {kind} in {time.time() - t0:.0f}s', flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    summary = {'args': vars(args), 'reference': REFERENCE,
               'cost': summarise(samples, 'cost'), 'reward': summarise(samples, 'reward')}
    with open(os.path.join(args.out_dir, f'{tag}.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(args.out_dir, f'{tag}.jsonl'), 'w', encoding='utf-8') as fh:
        for s in samples:
            fh.write(json.dumps({k: v for k, v in s.items() if k != 'sequence'}, ensure_ascii=False) + '\n')
    print(f'\nwrote {args.out_dir}/{tag}.{{json,jsonl}}')


if __name__ == '__main__':
    main()
