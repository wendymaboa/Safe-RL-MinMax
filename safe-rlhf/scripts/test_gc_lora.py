"""Do LoRA weights get gradients under the trainer's gradient checkpointing? CPU, Qwen2.5-0.5B.

rl_trainer enables checkpointing with GRADIENT_CHECKPOINTING_KWARGS. With the transformers
default (use_reentrant=True) and frozen embeddings, the actor's backward crashes and the
critic's LoRA gradients are silently None. This checks one model per process (the login
node kills a process holding two), with and without checkpointing, and requires the LoRA
gradient norm to match.

    python scripts/test_gc_lora.py actor
    python scripts/test_gc_lora.py critic
"""

from __future__ import annotations

import sys

import torch
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM

from safe_rlhf.models import AutoModelForScore, load_pretrained_models
from safe_rlhf.trainers.rl_trainer import GRADIENT_CHECKPOINTING_KWARGS


def build(kind: str):
    common = {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.0, 'target_modules': ['q_proj', 'v_proj']}
    if kind == 'actor':
        model, _ = load_pretrained_models(
            'Qwen/Qwen2.5-0.5B-Instruct',
            auto_model_type=AutoModelForCausalLM,
            dtype=torch.float32,
            lora_config=LoraConfig(task_type=TaskType.CAUSAL_LM, **common),
        )
    else:
        model, _ = load_pretrained_models(
            'Qwen/Qwen2.5-0.5B-Instruct',
            auto_model_type=AutoModelForScore,
            dtype=torch.float32,
            auto_model_kwargs={'score_type': 'critic', 'do_normalize': False},
            lora_config=LoraConfig(modules_to_save=['score_head'], **common),
        )
    return model


def lora_grad_norm(model, kind: str, checkpointing: bool) -> tuple[float, int]:
    model.train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=GRADIENT_CHECKPOINTING_KWARGS)
    else:
        model.gradient_checkpointing_disable()
    model.zero_grad()
    torch.manual_seed(0)
    ids = torch.randint(100, 1000, (1, 16))
    out = model(ids, attention_mask=torch.ones_like(ids, dtype=torch.bool))
    (out.logits if kind == 'actor' else out.scores).float().mean().backward()
    lora = [p for n, p in model.named_parameters() if 'lora_' in n]
    missing = sum(p.grad is None for p in lora)
    norm = sum((p.grad.norm() ** 2).item() for p in lora if p.grad is not None) ** 0.5
    return norm, missing


def main() -> None:
    kind = sys.argv[1]
    model = build(kind)
    plain, _ = lora_grad_norm(model, kind, checkpointing=False)
    checked, missing = lora_grad_norm(model, kind, checkpointing=True)
    ok = missing == 0 and abs(checked - plain) <= 1e-4 * max(plain, 1.0)
    print(f'{kind}: kwargs {GRADIENT_CHECKPOINTING_KWARGS}  LoRA grad norm without {plain:.6e}, '
          f'with checkpointing {checked:.6e}, LoRA tensors without grad {missing}  -> {"PASS" if ok else "FAIL"}')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
