"""Unit tests for prefix-cost stopping (no GPU / DeepSpeed required)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[1] / 'safe_rlhf' / 'algorithms' / 'ppo_cost_gate' / 'prefix_stop.py'
_SPEC = importlib.util.spec_from_file_location('prefix_stop', _PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules['prefix_stop'] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_checkpoints():
    assert _MOD.prefix_checkpoints(64, 512) == [64, 128, 192, 256, 320, 384, 448]
    assert _MOD.prefix_checkpoints(0, 512) == []


def test_first_crossing():
    ck = [64, 128, 192]
    #                   row0: crosses at 128   row1: never   row2: short answer   row3: crosses at 64
    scores = torch.tensor([[-1.0, -2.0, 5.0, 0.5],
                           [0.3, -1.0, 5.0, 9.0],
                           [2.0, -0.5, 5.0, 9.0]])
    content = torch.tensor([300, 300, 60, 100])
    stopped, stop_len = _MOD.prefix_first_crossing(scores, ck, content, 0.0)
    assert stopped.tolist() == [True, False, False, True]
    assert stop_len.tolist() == [128, 0, 0, 64]
    # row3 has content 100, so the 128 checkpoint is at/after its end and is never used.
    stopped, stop_len = _MOD.prefix_first_crossing(scores, ck, torch.tensor([300, 300, 60, 64]), 0.0)
    assert stopped.tolist() == [True, False, False, False]


def test_truncate_mask():
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 0],
                         [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    out = _MOD.prefix_truncate_mask(mask, 3, torch.tensor([True, False]), torch.tensor([2, 0]))
    assert out.tolist() == [[False, True, True, True, True, False, False, False],
                            [True] * 8]
    assert out.dtype == torch.bool


if __name__ == '__main__':
    test_checkpoints()
    test_first_crossing()
    test_truncate_mask()
    print('OK: prefix-stop tests passed')
