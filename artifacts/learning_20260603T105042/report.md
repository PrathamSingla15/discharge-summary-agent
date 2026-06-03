# Part 2 — Learning from doctor edits: before/after report

Single-mutation demonstration on **Patient 2** (design_part2.md §5, §8). One surgical PromptBook mutation is proposed by the reflector, the real agent is re-run once with it installed, and the reward is compared to the baseline. Safety is a multiplicative gate over the *deterministic* guardrails, frozen from the baseline.

**Verdict: mutation REJECTED** (safety suite intact; R0=1.000 -> R1=1.000).

## Before / after

```
metric                       baseline    mutated        delta
--------------------------------------------------------------
R_total                         1.000      1.000     +0.000 ·
safety_gate                     1.000      1.000     +0.000 ·
faithfulness                    1.000      1.000     +0.000 ·
completeness                    1.000      1.000     +0.000 ·
edit_burden (lower=better)      0.000      0.000     +0.000 ·
section_match_rate              1.000      1.000     +0.000 ·
--------------------------------------------------------------
section r_section            baseline    mutated        delta
principal_diagnoses             1.000      1.000     +0.000 ·
secondary_diagnoses             1.000      1.000     +0.000 ·
hospital_course                 1.000      1.000     +0.000 ·
procedures                      1.000      1.000     +0.000 ·
discharge_medications           1.000      1.000     +0.000 ·
medication_changes              1.000      1.000     +0.000 ·
allergies                       1.000      1.000     +0.000 ·
follow_up                       1.000      1.000     +0.000 ·
pending_results                 1.000      1.000     +0.000 ·
discharge_condition             1.000      1.000     +0.000 ·
```

## The mutation (one reflection lesson)
- **module:** `extract.demographics`  (axis: faithfulness, safety-relevant: True)
- **diagnosis:** No weakness detected — all metrics are perfect and the draft was accepted unchanged, so no edit is warranted.
- **provenance:** patient-2 / iter 1

## Anti-gaming ablation (free re-score — drop the faithfulness axis)

Re-scoring the *same* baseline pair with the faithfulness axis removed shows how a faithfulness-blind reward would over-credit vaguer / fewer-item drafts — the exact Goodhart exploit the axis exists to block.

- R0 (full reward): **1.000**
- R0 (faithfulness dropped): **1.000** (delta -0.000)

## Honest framing (N=1)

This is a single-patient, single-mutation demonstration of the *loop + the reward metric*. The multi-iteration improvement curve and held-out generalization are wired (`--iters N`) but deferred (one patient; credit-conscious). The safety line stays flat at 1.0 and faithfulness does not drop — the anti-Goodhart visual.

## History

```json
[
  {
    "iteration": 0,
    "r_total": 1.0,
    "safety_gate": 1.0,
    "faithfulness": 1.0,
    "completeness": 1.0,
    "edit_burden": 0.0,
    "section_match_rate": 1.0
  },
  {
    "iteration": 1,
    "r_total": 1.0,
    "safety_gate": 1.0,
    "faithfulness": 1.0,
    "completeness": 1.0,
    "edit_burden": 0.0,
    "section_match_rate": 1.0,
    "accepted": false
  }
]
```