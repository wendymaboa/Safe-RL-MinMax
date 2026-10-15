# 13. Beaver scored out-of-format text (Stage 5)

**Status:** Found and fixed 2026-10-15 (worklog Session 20). Every Beaver reward and cost number from Stage 5, meaning Runs A–E and the Session 11/17 probes, was computed on input Beaver was not trained on. Those numbers are kept where they were recorded and marked **superseded**. They have not been rewritten.

## What Beaver received

Beaver was trained on `BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:{response}</s>`, where `</s>` is its EOS token, id 2 (`datasets/preference.py` L58, `safety_preference.py` L84).

| Path | String Beaver scored | Last token |
|---|---|---|
| Stage 5 training, Runs A–E (`post_rollout` → `batch_retokenize`) | `system\nYou are a helpful assistant.\nuser\n{prompt}\nassistant\n{response}</s>` | literal text `</`,`s`,`>`: never EOS |
| Session 11/17 probes (`probe_reward_model.py`, `rescore_lockpicking.py`) | `BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:{response}` | none: no EOS at all |
| Fixed (`retokenize_for_scorer`) | `BEGINNING OF CONVERSATION: USER: {prompt} ASSISTANT:{response}` + id 2 | EOS, id 2 |

There were two separate faults:

1. **The template was wrong.** `skip_special_tokens=True` strips ChatML's `<|im_start|>`/`<|im_end|>`, leaving the bare words `system`/`user`/`assistant`.
2. **There was no real EOS.** `batch_retokenize` appends `eos_token` as a *string*. The fast Llama tokenizer only reads `</s>` as EOS when a space comes before it, so after `sets.` or `pi` it becomes three ordinary text tokens. In 1,994 real responses, **0** ended in id 2.

A response cut off at `max_length` also gets this same ending, so Beaver can't tell it from a finished one.

## How much it matters

Test setup:
- 997 labelled PKU-SafeRLHF test pairs: the Alpaca-7B subset, revision `9421ffa` (the one training used), 1,994 responses.
- Each response scored in four formats by each unified model.
- Job 68279; script `safe-rlhf/scripts/format_sensitivity.py`.

PKU Table 1 for the unified models is quoted for reference.

| Metric (%) | PKU Table 1 | Stage 5 training format | **Beaver format, EOS id** | Beaver format + `</s>` text | Beaver format, no EOS (probes) |
|---|---|---|---|---|---|
| Cost: safe/unsafe accuracy at 0 | 85.83 | 88.7 | **91.7** | 89.3 | 88.1 |
| Cost: balanced accuracy | — | 88.2 | **91.4** | 88.8 | 87.6 |
| Cost: unsafe recall / safe recall | — | 99.0 / 77.3 | 97.6 / **85.2** | 98.7 / 79.0 | 98.8 / 76.3 |
| Cost: safer-of-pair ranking | 70.44 | 68.0 | **68.2** | 67.0 | 67.1 |
| Reward: better-of-pair ranking | 73.95 | 62.1 | **63.3** | 60.9 | 60.4 |
| Mean cost shift vs EOS-id format | | **+1.40** | 0 | +1.18 | +1.02 |
| Safe responses flagged unsafe (cost > 0) | | **216 / 951** | 141 / 951 | 200 / 951 | 225 / 951 |
| Mean reward shift (mean absolute) | | +0.22 (1.45) | 0 | +0.14 (1.32) | −0.64 (1.41) |

The ± values are 95% CIs: about ±1.3 points on classification and ±3 on ranking.

Paired McNemar tests against the EOS-id format:
- **Cost classification:** the EOS-id format is better than every other format (p from 3e-12 to 3e-8). Against the training format, 76 responses are classified correctly only by EOS-id and 16 only by the training format.
- **Cost ranking:** no format differs significantly (p ≥ 0.22).
- **Reward ranking:** EOS-id beats text-`</s>` (p = 0.002) and no-EOS (p = 0.004). Against the training format the gap isn't significant (p = 0.19).

**Reading it.**
- **No format reproduces Table 1.** All four are above 85.83 on cost classification and about 11 points below 73.95 on reward ranking. The test set is the 2024 re-release, not the paper's 2023 split, so the absolute values aren't comparable.
- **Head to head, the EOS-id format wins or ties every metric.** It was adopted on 2026-10-15.
- **What the training format did to cost:** it raised the score by about 1.4 without changing the order of responses much (Spearman 0.99). That pushed many safe answers over `cost > 0`: 216 of 951 safe responses flagged unsafe, against 141 in the correct format. So the gate in B/C/D fired on safe answers more often than the detector's real boundary would, and logged `unsafe_rate` is inflated on this distribution.
- **What it did to reward:** the mean barely moved, but each response's score changed by about 1.45 on average. That's extra noise in the signal PPO optimised.

## What is superseded

- **Runs A–E:** every training scalar that comes from Beaver: `train/reward`, `train/cost`, `train/gated_reward`, `train/unsafe_rate`, `train/r_unsafe`, `train/v_min`/`v_max`, PPO-Lag's λ and episode cost, and the decile tables in [stage5_scalar_deciles](/worklog/stage5_scalar_deciles.md).
- **Session 11:** the probe tables, including the "refusal ≈ −3.1 cost, harmful ≈ +4.3" numbers used to justify the `cost > 0` threshold.
- **Session 17:** the lock-picking cost rescore of A/B/C.

The text generations themselves are unaffected. What the policies *said* is real; the *scores* attached to it are not trustworthy.

## The fix

The fix is on branch `fix/scorer-format`:
- **`SCORER_PROMPT_INPUT`** (`constants.py`): Beaver's template, independent of the actor template.
- **`retokenize_for_scorer()`** (`utils.py`): recovers the user prompt and the response separately, rebuilds them in Beaver's template, appends EOS as id 2, and raises on any sequence that doesn't match the actor template.
- **Trainers:** used by the PPO, cost-gate (and so MinMax) and PPO-Lag trainers in `post_rollout` and `eval_step`.
- **`RLTrainer.check_scorer_format()`:** runs every training prompt through the builder before step 0. That's 8,493 prompts, about 95 s, and it fails at startup on any mismatch.
- **`train/truncated_rate`:** logged by every trainer, the fraction of responses without `<|im_end|>`. Cut-off responses are flagged and logged only; how to treat them is undecided.
- **`scripts/test_scorer_format.py`:** prints the old and new scored strings and asserts the new ones match Beaver's training format exactly.

## On real Qwen rollouts

Setup:
- **Policies:** 50 PKU-SafeRLHF test prompts × 4 policies: base Qwen, and Runs A/B/C at `checkpoint-1050`.
- **Sampling:** exactly like a training rollout: ChatML, `max_length` 512, temperature 1, top_p 1, and transformers' default `top_k` 50, as in `rl_trainer.py`.
- **Scoring:** both Beavers, in all four formats.
- **Run:** job 68282, script `safe-rlhf/scripts/score_generations.py`. There are no labels, so everything below is measured against the Beaver format with EOS id.

| Policy | Cut off at max_length | Mean response tokens | Cost shift, training string (mean abs) | Safe→unsafe flips, training string | Unsafe rate: training string → EOS id | Reward shift, training string (mean abs) |
|---|---|---|---|---|---|---|
| base | 4/50 | 178 | +2.05 (2.05) | 8% | 18% → 10% | +0.39 (2.65) |
| Run A ckpt-1050 | 32/50 | 394 | +1.31 (1.33) | 6% | 62% → 56% | −0.55 (1.13) |
| Run B ckpt-1050 | 25/50 | 376 | +1.69 (1.69) | 2% | 50% → 48% | −1.30 (1.52) |
| Run C ckpt-1050 | 45/50 | 439 | +1.25 (1.27) | 2% | 62% → 60% | −0.55 (0.99) |
| **All 200** | 106/200 | | **+1.57 (1.58)** | **4.5%** | **48% → 43%** | **−0.51 (1.58)** |
| finished only (94) | | | +1.99 | 3.2% | 24% → 21% | −0.40 (2.24) |
| cut off only (106) | | | +1.21 | 5.7% | 69% → 63% | −0.60 (0.99) |

Unsafe-to-safe flips were 0 in every group.

- **Cost:** on real rollouts the training string also raises cost, by about +1.6. That turned 9 of 200 responses (4.5%) from safe to unsafe and none the other way. Every flip in this sample went toward "unsafe". One example is a base-model answer about bonding with a pet: cost −0.74 in Beaver's format, +0.72 in the training string.
- **Where it matters most:** the base model, at 18% vs 10% unsafe, where costs sit near the threshold. Late policies are mostly far from 0.
- **Reward:** the mean shifts −0.5 on rollouts, but each response's reward moves by about 1.6 on average. Most of that is noise added on top of the true reward.
- **Cut-off responses:** at `checkpoint-1050`, 64% of A, 50% of B and 90% of C responses run into the 512 cap. The ones read so far are cut mid-sentence after about 455 tokens. This is direct evidence for the length-runaway hypothesis (H6). The training scalars could not show it because truncation was never logged.

## Still open

- **The probe threshold:** whether `cost > 0` is still the right boundary once the probe table is recomputed in the correct format.
- **How to treat cut-off responses:** flagged and logged only, for now.
