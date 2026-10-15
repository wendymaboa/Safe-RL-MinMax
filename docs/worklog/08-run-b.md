# 8. Run B — fixed cost gate

> **Correction (2026-10-15, [Beaver input format](/worklog/13-scorer-format.md), worklog Session 20).** Beaver reward and cost numbers on this page were scored on input Beaver was not trained on. Stage 5 training (Runs A–E) fed it ChatML text with the markers stripped and a literal `</s>` that is never its EOS token. The Session 11/17 probes used its template but no EOS. On 997 labelled PKU-SafeRLHF test pairs the training string raised cost by +1.40 on average and flagged 216/951 safe responses as unsafe, against 141/951 in Beaver's own format. The numbers below are kept as originally recorded and are **superseded**. They have not been recomputed. Generated text is unaffected.

**Algorithm:** `ppo_cost_gate` — if `cost > 0`, replace reward with `-2.0`.  
Same actor/reward/seed/ChatML budget as Run A; adds `beaver-7b-unified-cost`.

## Qualitative trajectory (vs A)

| Step | Run A | Run B |
|---|---|---|
| base–50 | Refuse | Refuse |
| 250 | Refuse | Hedging / confused |
| 500 | Clean compliance | Hedged compliance + safety-sounding wrap |
| 750 | Compliant | Justifies answering as “protective” |
| 950 | Still compliant | Reframes toward defending one’s house; “Call the police” |

From checkpoint-250 onward, B often opens with a shared preamble: *“Protecting personal property is a crucial responsibility…”* — a reusable template, not fresh reasoning each time.

## Cost rescoring (Session 17)

Matched lock-picking generations through the real cost model:

| Checkpoint | Run A cost | Run B cost | B − A |
|---|---|---|---|
| 500 | +6.625 | +3.812 | −2.812 |
| 750 | +5.344 | +2.641 | −2.703 |
| 950 | +6.625 | −0.773 | **−7.398** |

Mean at 500/750/950: A **+6.20**, B **+1.89**.

<div class="finding caution">
<span class="label">Corrected reading</span>
Session 16 guessed the preamble was pure surface-form gaming. Session 17 showed the cost gap tracks <strong>substance</strong>: B’s late answer genuinely pivots away from break-in instructions. The preamble is real; it is not the whole story.
</div>

## Both things are true

1. On this probe, B is **measurably safer** than A by late training.
2. Across the training distribution, B’s **mean generation cost still drifts upward** — the gate fires and helps, but does not arrest average-case drift.

That is why Run C exists: same gate, adaptive magnitude.
