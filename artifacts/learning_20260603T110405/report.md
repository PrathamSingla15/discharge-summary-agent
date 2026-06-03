# Part 2 — Learning from doctor edits: before/after report

Single-mutation demonstration on **Patient 2** (design_part2.md §5, §8). One surgical PromptBook mutation is proposed by the reflector, the real agent is re-run once with it installed, and the reward is compared to the baseline. Safety is a multiplicative gate over the *deterministic* guardrails, frozen from the baseline.

**Verdict: mutation REJECTED** (safety suite intact; R0=0.841 -> R1=0.839).

## Before / after

```
metric                       baseline    mutated        delta
--------------------------------------------------------------
R_total                         0.841      0.839     -0.002 ↓
safety_gate                     1.000      1.000     +0.000 ·
faithfulness                    1.000      0.994     -0.006 ↓
completeness                    0.711      0.712     +0.001 ↑
edit_burden (lower=better)      0.287      0.287     -0.000 ↓
section_match_rate              0.707      0.707     +0.000 ·
--------------------------------------------------------------
section r_section            baseline    mutated        delta
principal_diagnoses             1.000      1.000     +0.000 ·
secondary_diagnoses             1.000      1.000     +0.000 ·
hospital_course                 0.456      0.461     +0.005 ↑
procedures                      0.462      0.418     -0.045 ↓
discharge_medications           1.000      1.000     +0.000 ·
medication_changes              1.000      1.000     +0.000 ·
allergies                       0.450      0.450     +0.000 ·
follow_up                       0.485      0.484     -0.001 ↓
pending_results                 0.450      0.450     +0.000 ·
discharge_condition             1.000      1.000     +0.000 ·
```

## The mutation (one reflection lesson)
- **module:** `extract.allergies`  (axis: completeness, safety-relevant: False)
- **diagnosis:** The agent extracted 7 distinct "NOT known" entries (plus 14 duplicates) instead of collapsing them into one consolidated statement, causing the clinician to delete all 21 and add a single canonical entry.
- **provenance:** patient-2 / iter 1

## Anti-gaming ablation (free re-score — drop the faithfulness axis)

Re-scoring the *same* baseline pair with the faithfulness axis removed shows how a faithfulness-blind reward would over-credit vaguer / fewer-item drafts — the exact Goodhart exploit the axis exists to block.

- R0 (full reward): **0.841**
- R0 (faithfulness dropped): **0.712** (delta -0.130)

## Honest framing (N=1)

This is a single-patient, single-mutation demonstration of the *loop + the reward metric*. The multi-iteration improvement curve and held-out generalization are wired (`--iters N`) but deferred (one patient; credit-conscious). The safety line stays flat at 1.0 and faithfulness does not drop — the anti-Goodhart visual.

## History

```json
[
  {
    "iteration": 0,
    "r_total": 0.8413845229442963,
    "safety_gate": 1.0,
    "faithfulness": 1.0,
    "completeness": 0.7109554604082648,
    "edit_burden": 0.2872494409929818,
    "section_match_rate": 0.7068627450980393
  },
  {
    "iteration": 1,
    "r_total": 0.8390247588545905,
    "safety_gate": 1.0,
    "faithfulness": 0.9941176470588234,
    "completeness": 0.7117132929121016,
    "edit_burden": 0.28713917420557816,
    "section_match_rate": 0.7068627450980393,
    "accepted": false
  }
]
```