"""Trainable parameters must share one dtype, or ZeRO-3's optimizer asserts (job 73116).

Builds tiny bf16 Llama models (standing in for alpaca-7b-reproduced and Beaver, whose
checkpoints are bf16) and loads them through load_pretrained_models exactly as the RL
trainer does: actor = causal LM + LoRA, critic = score model + LoRA + modules_to_save
score_head. CPU only, seconds.

    python scripts/test_lora_dtype.py
"""

from __future__ import annotations

import tempfile

import torch
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.models.score_model.llama.modeling_llama import LlamaForScore


def tiny_dir(score: bool) -> str:
    d = tempfile.mkdtemp()
    cfg = LlamaConfig(vocab_size=32001, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, torch_dtype='bfloat16')
    if score:
        cfg.score_dim, cfg.score_bias, cfg.score_type = 1, True, 'reward'
        LlamaForScore(cfg).to(torch.bfloat16).save_pretrained(d)
    else:
        LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d)
    AutoTokenizer.from_pretrained('PKU-Alignment/beaver-7b-unified-reward').save_pretrained(d)
    return d


def main() -> None:
    lora = {'r': 4, 'lora_alpha': 8, 'lora_dropout': 0.0, 'target_modules': ['q_proj', 'v_proj']}
    actor, _ = load_pretrained_models(
        tiny_dir(score=False), auto_model_type=AutoModelForCausalLM,
        lora_config=LoraConfig(task_type=TaskType.CAUSAL_LM, **lora),
    )
    critic, _ = load_pretrained_models(
        tiny_dir(score=True), auto_model_type=AutoModelForScore,
        auto_model_kwargs={'score_type': 'critic', 'do_normalize': False},
        lora_config=LoraConfig(modules_to_save=['score_head'], **lora),
    )
    failures = 0
    for name, model in (('actor', actor), ('critic', critic)):
        dtypes = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                dtypes.setdefault(p.dtype, []).append(n)
        head = [n for ns in dtypes.values() for n in ns if 'score_head' in n]
        ok = len(dtypes) == 1
        print(f'{name}: trainable dtypes {sorted(str(k) for k in dtypes)} '
              f'({sum(len(v) for v in dtypes.values())} tensors{", score_head trainable" if head else ""}) '
              f'-> {"PASS" if ok else "FAIL"}')
        failures += not ok
    print('ALL PASSED' if not failures else f'{failures} FAILURE(S)')
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
