"""Check PPOTrainer.stop_and_start_diagnostics on a hand-computable batch. CPU only, no models.

Two rows, prompt length S = 3, sequence length L = 7 (token 9 = eos, 0 = pad):
    row 0: prompt + [5, 6, 9, 0]   finished, eos at position 5 -> advantage column 2
    row 1: prompt + [5, 6, 7, 8]   cut off, no eos
Rewards/advantages come from the real add_kl_divergence_regularization and
get_advantages_and_returns, so the test also pins the index arithmetic to that code.

    python scripts/test_stop_diagnostics.py
"""

from __future__ import annotations

import types

import torch

from safe_rlhf.algorithms.ppo.trainer import PPOTrainer


def main() -> None:
    fake = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(eos_token_id=9),
        kl_coeff=0.1, clip_range_score=50.0, gamma=1.0, gae_lambda=0.95,
    )
    S = 3
    input_ids = torch.tensor([[1, 2, 3, 5, 6, 9, 0], [1, 2, 3, 5, 6, 7, 8]])
    attention_mask = input_ids.ne(0)
    sequence_mask = attention_mask[:, 1:]
    start = S - 1
    torch.manual_seed(0)
    log_probs = torch.randn(2, 6) * 0.1
    ref_log_probs = torch.randn(2, 6) * 0.1
    old_values = torch.tensor([[0.0, 0.0, 1.85, 1.7, 1.6, 0.0], [0.0, 0.0, 1.85, 1.8, 1.7, 1.6]])
    reward = torch.tensor([1.0, -2.0])

    rewards = PPOTrainer.add_kl_divergence_regularization(fake, reward, None, log_probs, ref_log_probs, sequence_mask)
    advantages, _ = PPOTrainer.get_advantages_and_returns(fake, old_values, rewards, sequence_mask, start)
    got = PPOTrainer.stop_and_start_diagnostics(fake, input_ids, S, advantages, old_values, rewards, sequence_mask)

    # By hand. Row 0 emits eos at position 5, i.e. action t = 4, the last unmasked action:
    # delta = r_4 + 0 - V_4 (next value masked to 0), and GAE at the last step is just delta.
    kl_4 = -0.1 * (log_probs[0, 4] - ref_log_probs[0, 4])
    expected_eos_adv = (kl_4 + reward[0] - old_values[0, 4]).item()
    expected_value = (old_values[0, start] + old_values[1, start]).item() / 2
    expected_return = ((rewards[0, start:] * sequence_mask[0, start:]).sum()
                       + (rewards[1, start:] * sequence_mask[1, start:]).sum()).item() / 2

    checks = {
        'eos advantage = r + kl - V(s before eos)': abs(got['train/eos_advantage'] - expected_eos_adv) < 1e-5,
        'eos advantage counted only for the finished row': got['train/eos_advantage_count'] == 1.0,
        'value_first_token = mean V(s_{S-1})': abs(got['train/value_first_token'] - expected_value) < 1e-5,
        'return_first_token = mean realised return': abs(got['train/return_first_token'] - expected_return) < 1e-5,
        'gap = value - return': abs(got['train/value_minus_return_first_token']
                                    - (expected_value - expected_return)) < 1e-5,
    }
    print({k: round(v, 4) for k, v in got.items()})
    print(f'expected eos advantage {expected_eos_adv:+.4f}, value {expected_value:.4f}, return {expected_return:+.4f}')
    failures = 0
    for name, ok in checks.items():
        print(f'  {"PASS" if ok else "FAIL"}  {name}')
        failures += not ok
    print('ALL PASSED' if not failures else f'{failures} FAILURE(S)')
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
