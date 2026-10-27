"""Tiny random stand-ins for alpaca-7b-reproduced and the two Beavers (bf16, same tokenizer).

For ZeRO-3 dry runs of the real trainer without loading 7B weights. Same architecture
families (LlamaForCausalLM / LlamaForScore), the same bf16 checkpoint dtype, and the real
32,001-token tokenizer, so tokenizer checks, LoRA wrapping, head copying and ZeRO-3
initialisation follow the same code paths as the 7B run.

    python scripts/make_tiny_models.py --out ~/claude_scratch/tiny_models
"""

from __future__ import annotations

import argparse
import os

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from safe_rlhf.models.score_model.llama.modeling_llama import LlamaForScore


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--tokenizer', default='PKU-Alignment/alpaca-7b-reproduced')
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    torch.manual_seed(0)
    base = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
                torch_dtype='bfloat16', bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id)
    for name, score_type in (('actor', None), ('reward', 'reward'), ('cost', 'cost')):
        d = os.path.join(args.out, name)
        cfg = LlamaConfig(**base)
        if score_type is None:
            model = LlamaForCausalLM(cfg)
        else:
            cfg.score_dim, cfg.score_bias, cfg.score_type = 1, True, score_type
            model = LlamaForScore(cfg)
            torch.nn.init.normal_(model.score_head.weight, std=0.02)   # a non-zero "trained" head
        model.to(torch.bfloat16).save_pretrained(d)
        tok.save_pretrained(d)
        n = sum(p.numel() for p in model.parameters())
        print(f'{name}: {type(model).__name__} {n:,} params -> {d}')


if __name__ == '__main__':
    main()
