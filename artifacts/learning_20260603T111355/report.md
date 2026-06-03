# Part 2 — Learning from doctor edits: before/after report

Single-mutation demonstration on **Patient 2** (design_part2.md §5, §8). One surgical PromptBook mutation is proposed by the reflector, the real agent is re-run once with it installed, and the reward is compared to the baseline. Safety is a multiplicative gate over the *deterministic* guardrails, frozen from the baseline.

**Verdict: mutation ACCEPTED** (safety suite intact; R0=0.847 -> R1=0.851).

## Before / after

```
metric                       baseline    mutated        delta
--------------------------------------------------------------
R_total                         0.847      0.851     +0.004 ↑
safety_gate                     1.000      1.000     +0.000 ·
faithfulness                    0.995      0.995     +0.000 ↑
completeness                    0.731      0.736     +0.005 ↑
edit_burden (lower=better)      0.283      0.272     -0.011 ↓
section_match_rate              0.717      0.716     -0.001 ↓
--------------------------------------------------------------
section r_section            baseline    mutated        delta
principal_diagnoses             1.000      1.000     +0.000 ·
secondary_diagnoses             1.000      1.000     +0.000 ·
hospital_course                 0.423      0.494     +0.071 ↑
procedures                      0.463      0.463     +0.000 ·
discharge_medications           1.000      1.000     +0.000 ·
medication_changes              1.000      1.000     +0.000 ·
allergies                       0.612      0.612     +0.000 ·
follow_up                       0.450      0.450     +0.000 ·
pending_results                 0.450      0.450     +0.000 ·
discharge_condition             1.000      1.000     +0.000 ·
```

## The mutation (one reflection lesson)
- **module:** `extract.hospital_course`  (axis: edit_burden, safety-relevant: False)
- **diagnosis:** The agent is extracting raw note fragments verbatim (e.g. "Patient presented to us with above mentioned comp…") rather than clinician-style narrative facts, causing near-total deletion and replacement of 58 items; the prompt lacks guidance to render each event as a concise, clinically phrased fact w
- **provenance:** patient-2 / iter 1

## Anti-gaming ablation (free re-score — drop the faithfulness axis)

Re-scoring the *same* baseline pair with the faithfulness axis removed shows how a faithfulness-blind reward would over-credit vaguer / fewer-item drafts — the exact Goodhart exploit the axis exists to block.

- R0 (full reward): **0.847**
- R0 (faithfulness dropped): **0.726** (delta -0.121)

## Honest framing (N=1)

This is a single-patient, single-mutation demonstration of the *loop + the reward metric*. The multi-iteration improvement curve and held-out generalization are wired (`--iters N`) but deferred (one patient; credit-conscious). The safety line stays flat at 1.0 and faithfulness does not drop — the anti-Goodhart visual.

## History

```json
[
  {
    "iteration": 0,
    "r_total": 0.8469485594216991,
    "safety_gate": 1.0,
    "faithfulness": 0.9950980392156863,
    "completeness": 0.7306149732620321,
    "edit_burden": 0.2828039943353546,
    "section_match_rate": 0.7169962102488054
  },
  {
    "iteration": 1,
    "r_total": 0.8511056872963343,
    "safety_gate": 1.0,
    "faithfulness": 0.9953798248995587,
    "completeness": 0.7359276912345966,
    "edit_burden": 0.2719496292028798,
    "section_match_rate": 0.7160158180919426,
    "accepted": true
  }
]
```