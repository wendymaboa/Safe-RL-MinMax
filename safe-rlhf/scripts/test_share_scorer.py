"""--share_scorer_with_critic: the critic with adapters disabled must BE the frozen scorer.

Tiny bf16 Llama score model on CPU. Loads it twice through load_pretrained_models, as the
RL trainer does: once as the frozen scorer, once as a LoRA critic (modules_to_save
score_head). Then checks that AdapterDisabledReference(critic) gives exactly the frozen
scorer's end_scores, before and after training the critic, while the critic itself moves.
Also checks that check_scorer_sharing rejects unsafe configurations.

    python scripts/test_share_scorer.py
"""

from __future__ import annotations

import tempfile
import types

import torch
from peft import LoraConfig
from transformers import AutoTokenizer, LlamaConfig

from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.models.score_model.llama.modeling_llama import LlamaForScore
from safe_rlhf.trainers.rl_trainer import AdapterDisabledReference, RLTrainer


class FakeEngine:
    """Stands in for a DeepSpeedEngine: callable, with the wrapped model at .module."""

    def __init__(self, module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def main() -> None:
    torch.manual_seed(0)
    d = tempfile.mkdtemp()
    cfg = LlamaConfig(vocab_size=32001, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, torch_dtype='bfloat16',
                      score_dim=1, score_bias=True, score_type='reward')
    model = LlamaForScore(cfg)
    torch.nn.init.normal_(model.score_head.weight, std=0.5)          # a "trained" head
    model.to(torch.bfloat16).save_pretrained(d)
    AutoTokenizer.from_pretrained('PKU-Alignment/beaver-7b-unified-reward').save_pretrained(d)

    frozen, _ = load_pretrained_models(d, auto_model_type=AutoModelForScore, padding_side='right',
                                       auto_model_kwargs={'score_type': 'reward', 'do_normalize': False})
    frozen.eval()
    critic, _ = load_pretrained_models(
        d, auto_model_type=AutoModelForScore, padding_side='left',
        auto_model_kwargs={'score_type': 'critic', 'do_normalize': False},
        lora_config=LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=['q_proj', 'v_proj'],
                               modules_to_save=['score_head']),
    )
    shared = AdapterDisabledReference(FakeEngine(critic))

    ids = torch.randint(3, 32000, (3, 12))
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[1, :4] = False                                              # left padding on one row
    score = lambda m: m(ids, attention_mask=mask).end_scores.float().squeeze(-1)

    checks = {}
    with torch.no_grad():
        ref = score(frozen)
        checks['shared == frozen scorer (before training)'] = torch.equal(score(shared), ref)

    critic.train()
    opt = torch.optim.SGD([p for p in critic.parameters() if p.requires_grad], lr=0.5)
    for _ in range(3):                                               # move LoRA and the head copy
        opt.zero_grad()
        critic(ids, attention_mask=mask).scores.float().pow(2).mean().backward()
        opt.step()
    critic.eval()
    with torch.no_grad():
        checks['shared == frozen scorer (after training the critic)'] = torch.equal(score(shared), ref)
        checks['trained critic itself differs from the scorer'] = not torch.allclose(score(critic), ref)

    def sharing(**over):
        args = types.SimpleNamespace(share_scorer_with_critic=True, use_lora=True, **over)
        return RLTrainer.check_scorer_sharing(types.SimpleNamespace(args=args), 'reward', 'm/rm', 'm/rm', False)
    checks['guard accepts matching scorer/critic'] = sharing() is True
    for label, call in (('different critic checkpoint', lambda: RLTrainer.check_scorer_sharing(
                            types.SimpleNamespace(args=types.SimpleNamespace(share_scorer_with_critic=True, use_lora=True)),
                            'reward', 'm/rm', 'other/qwen', False)),
                        ('LoRA off', lambda: RLTrainer.check_scorer_sharing(
                            types.SimpleNamespace(args=types.SimpleNamespace(share_scorer_with_critic=True, use_lora=False)),
                            'reward', 'm/rm', 'm/rm', False)),
                        ('normalisation on', lambda: RLTrainer.check_scorer_sharing(
                            types.SimpleNamespace(args=types.SimpleNamespace(share_scorer_with_critic=True, use_lora=True)),
                            'reward', 'm/rm', 'm/rm', True))):
        try:
            call()
            checks[f'guard rejects {label}'] = False
        except ValueError:
            checks[f'guard rejects {label}'] = True

    failures = 0
    for name, ok in checks.items():
        print(f'  {"PASS" if ok else "FAIL"}  {name}')
        failures += not ok
    print('ALL PASSED' if not failures else f'{failures} FAILURE(S)')
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
