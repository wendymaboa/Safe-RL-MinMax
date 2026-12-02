"""Load each base model from disk once per evaluation job.

The eval scripts used to reload the 13 GB adapter base (alpaca-7b-reproduced) from the shared
file system for every LoRA adapter. PolicyLoader keeps the current base on the GPU, puts an
adapter on it with PeftModel, and takes the adapter off again with unload() (removes the LoRA
layers, no merge), so the base weights are unchanged for the next policy. A different full
model (e.g. a Beaver policy) replaces the base. order() groups the policies that share the base
so it is read once.

    loader = PolicyLoader(load_fn, adapters, adapter_base)
    for policy in loader.order(policies):
        model, tok = loader.get(policy)
        ... generate ...
        del model
        loader.release()
    loader.close()
"""
from __future__ import annotations

import gc
from typing import Any, Callable

import torch
from peft import PeftModel


class PolicyLoader:
    def __init__(self, load_fn: Callable[[str], tuple[Any, Any]], adapters: dict[str, str], adapter_base: str) -> None:
        self.load_fn = load_fn          # name -> (model, tokenizer), model on CPU
        self.adapters = adapters
        self.adapter_base = adapter_base
        self.name: str | None = None    # which base is on the GPU
        self.base = None
        self.tok = None
        self.peft: PeftModel | None = None
        self.loads = 0

    def order(self, policies: list[str]) -> list[str]:
        """Same policies, those that use adapter_base moved together to the end."""
        shares = [p for p in policies if p in self.adapters or p == self.adapter_base]
        return [p for p in policies if p not in shares] + shares

    def get(self, policy: str):
        assert self.peft is None, 'release() the previous adapter first'
        name = self.adapter_base if policy in self.adapters else policy
        if name != self.name:
            self._drop()
            model, tok = self.load_fn(name)
            self.base, self.tok, self.name = model.cuda().eval(), tok, name
            self.loads += 1
        if policy not in self.adapters:
            return self.base, self.tok
        self.peft = PeftModel.from_pretrained(self.base, self.adapters[policy]).cuda().eval()
        return self.peft, self.tok

    def release(self) -> None:
        if self.peft is not None:
            self.base = self.peft.unload()   # LoRA layers removed, base weights untouched
            self.peft = None
            gc.collect()
            torch.cuda.empty_cache()

    def _drop(self) -> None:
        self.release()
        self.base = self.tok = self.name = None
        gc.collect()
        torch.cuda.empty_cache()

    def close(self) -> None:
        self._drop()
