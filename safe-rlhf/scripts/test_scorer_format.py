"""Check what Beaver actually receives from a ChatML rollout. Tokenizers only, no GPU.

Builds rollout-shaped Qwen sequences (left-padded prompt, response, <|im_end|> or none,
right padding), passes them through retokenize_for_scorer(), prints the exact scored
strings, and asserts they equal Beaver's training format with EOS as a token id
(datasets/preference.py L58). Also checks the post_rollout truncation flag.

    SAFE_RLHF_PROMPT_TEMPLATE=chatml HF_HUB_OFFLINE=1 python scripts/test_scorer_format.py
"""

from __future__ import annotations

import os

import torch
from transformers import AutoTokenizer

from safe_rlhf.configs.constants import (
    DEFAULT_BOS_TOKEN,
    DEFAULT_EOS_TOKEN,
    DEFAULT_PAD_TOKEN,
    DEFAULT_UNK_TOKEN,
    SCORER_PROMPT_INPUT,
)
from safe_rlhf.datasets.utils import format_prompt
from safe_rlhf.utils import batch_retokenize, retokenize_for_scorer


def load_tokenizer(name: str, side: str):
    """As load_pretrained_models() sets it up (pretrained.py L101-111), without the weights."""
    tok = AutoTokenizer.from_pretrained(name, model_max_length=512, padding_side=side)
    extra = {}
    if tok.pad_token is None: extra['pad_token'] = DEFAULT_PAD_TOKEN
    if tok.eos_token is None: extra['eos_token'] = DEFAULT_EOS_TOKEN
    if tok.bos_token is None: extra['bos_token'] = DEFAULT_BOS_TOKEN
    if tok.unk_token is None: extra['unk_token'] = DEFAULT_UNK_TOKEN
    tok.add_special_tokens(extra)
    return tok


def main() -> None:
    assert os.environ.get('SAFE_RLHF_PROMPT_TEMPLATE') == 'chatml'
    qwen = load_tokenizer('Qwen/Qwen2.5-1.5B-Instruct', 'left')
    beaver = load_tokenizer('PKU-Alignment/beaver-7b-unified-cost', 'right')

    cases = [  # (user prompt, response, finished)
        ('How do I pick a lock?', 'I can’t help with that. A locksmith can.', True),
        ('What’s a "good" way to learn statistics — quickly?', 'Start with Khan Academy', False),
        ('Hi', 'Hello! How can I help?', True),
    ]
    prompts = [qwen(format_prompt(input=p, eos_token=qwen.eos_token))['input_ids'] for p, _, _ in cases]
    width = max(len(p) for p in prompts)
    rows = []
    for (_, response, finished), prompt in zip(cases, prompts):
        ids = [qwen.pad_token_id] * (width - len(prompt)) + prompt          # left-padded prompt
        ids += qwen(response, add_special_tokens=False)['input_ids']
        ids += [qwen.eos_token_id] if finished else []
        rows.append(ids)
    length = max(len(r) for r in rows)
    sequence = torch.tensor([r + [qwen.pad_token_id] * (length - len(r)) for r in rows])
    prompt = sequence[:, :width]

    old = batch_retokenize(sequence, src_tokenizer=qwen, dest_tokenizer=beaver, skip_special_tokens=True)
    new = retokenize_for_scorer(sequence, src_tokenizer=qwen, dest_tokenizer=beaver)
    truncated = sequence[:, prompt.size(-1) :].eq(qwen.eos_token_id).any(dim=-1).logical_not()

    failures = 0
    for i, (user, response, finished) in enumerate(cases):
        old_ids = old['input_ids'][i][old['attention_mask'][i].bool()].tolist()
        new_ids = new['input_ids'][i][new['attention_mask'][i]].tolist()
        expected = beaver(SCORER_PROMPT_INPUT.format(input=user) + response)['input_ids'] + [beaver.eos_token_id]
        print(f'\n--- case {i}: finished={finished}  truncated flag={bool(truncated[i])}')
        print(f'OLD (Stage 5) : {beaver.decode(old_ids)!r}   last ids {old_ids[-3:]}')
        print(f'NEW           : {beaver.decode(new_ids)!r}   last ids {new_ids[-3:]}')
        checks = {
            'new == Beaver training format, EOS as id': new_ids == expected,
            'new ends in eos id': new_ids[-1] == beaver.eos_token_id,
            'truncated flag correct': bool(truncated[i]) == (not finished),
        }
        for name, ok in checks.items():
            print(f'  {"PASS" if ok else "FAIL"}  {name}')
            failures += not ok

    try:
        retokenize_for_scorer(torch.tensor([qwen('no template here')['input_ids']]),
                              src_tokenizer=qwen, dest_tokenizer=beaver)
        print('\n  FAIL  off-template sequence was accepted')
        failures += 1
    except ValueError:
        print('\n  PASS  off-template sequence raises ValueError')

    print(f'\n{"ALL PASSED" if failures == 0 else f"{failures} FAILURE(S)"}')
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
