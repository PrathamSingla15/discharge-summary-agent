# Part 2 — Learning from Doctor Edits

A reflection loop that learns from a simulated clinician's edits to the Part-1 draft and improves the
agent's prompts — **without touching model weights**. The improving artifact is a versioned `PromptBook`
(prompt overrides) + a `Playbook` (correction lessons). Full spec: [`../../design_part2.md`](../../design_part2.md).
Project overview (Part 1 + Part 2): [`../../README.md`](../../README.md).

## Pipeline (one credit-conscious mutation)
1. **Baseline** — reuse the existing Part-1 draft (`outputs/<patient>/discharge_summary.json`); no agent call.
2. **Simulated reviewer** (`reviewer.py`, "Dr. Aster") — a hidden, consistent policy → `doctor_final`:
   deterministic safety/value edits (`reviewer_policy.py`) + **per-section** LLM style edits
   (`google/gemini-3.1-flash-lite` — a different model family from the Claude agent, to avoid
   "reviewer-as-target" circularity). Per-section calls keep the response cache isolated (no cross-section noise).
3. **Reward** (`reward.py`, `diff.py`) — `R = SAFETY_GATE × (0.45·faithfulness + 0.35·completeness +
   0.20·(1−edit_burden))`, scored on the **structured draft** via a set-aligned diff (token-Jaccard;
   meds by RxNorm ingredient). Returns deterministic textual feedback for the reflector.
4. **Reflector** (`reflector.py`, `anthropic/claude-sonnet-4.6`) — ONE surgical prompt mutation on the
   weakest module (length-budgeted, no rigid quotas, fallback-to-prior on any degeneracy/LLMError).
5. **Gate** (`gate.py`) — re-run the **real** agent with the mutated PromptBook; accept iff the FROZEN
   deterministic safety suite holds (no dropped critical/high catch) **and** R1 > R0.
6. **Report** (`evaluate.py`) — before/after table, `scores.png`, and the drop-faithfulness ablation.

## Run
```bash
# single-mutation before/after on Patient 2 (defaults)
PYTHONPATH=. .venv/bin/python -m discharge_agent.learning.run_learning

# options
PYTHONPATH=. .venv/bin/python -m discharge_agent.learning.run_learning \
    --patient "data/patient2.pdf" --patient-id patient-2 --iters 1
```
Needs `OPENROUTER_API_KEY` in `.env`. Artifacts → `artifacts/learning_<ts>/`
(`report.md`, `history.json`, `scores.png`, `iter_00__baseline/`, `iter_01__reflection/`).
`--from-existing` reuses the Part-1 baseline so iter 0 costs zero LLM calls.

## Tests (no API key needed — LLMs mocked)
```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/test_diff.py tests/test_reward.py \
    tests/test_reviewer.py tests/test_gate.py tests/test_reflector.py -q
```

## Verified result (Patient 2, single mutation)
`R 0.847 → 0.851` (**accepted**) · edit_burden `0.283 → 0.272` · faithfulness held `0.995` ·
safety_gate `1.0` throughout. The reflector improved `extract.hospital_course` (+0.071) by guiding
clinician-style narrative facts over raw note fragments. Anti-gaming ablation: dropping the
faithfulness axis drops R by **0.121** (a faithfulness-blind reward would over-credit vaguer drafts).

## Safety & honesty
- **Multiplicative safety gate** over the **deterministic** Part-1 guardrails (citation / conflict /
  critical-value): any dropped known catch zeros the reward and blocks the mutation.
- **Zero-risk default**: with no active PromptBook, Part 1 behaves byte-for-byte as before.
- **N=1**: a single-patient, single-mutation demonstration; the multi-iteration curve is wired
  (`--iters N`) but deferred (credit-conscious). The reward is *distance-to-reviewer*, so "improvement"
  means closer to this reviewer's policy — not proven clinical correctness (real clinician edits would
  break that circularity). The Gemini reviewer (different family from the Claude agent/reflector)
  partially mitigates shared-blind-spot bias.
