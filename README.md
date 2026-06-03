# Discharge Summary Agent

An agentic AI that reads a patient's messy, **scanned** source-note PDFs and produces a **structured, clinically-safe discharge-summary _draft for clinician review_**. The overriding design goal is clinical safety: **never fabricate, never silently omit, flag the unknown.**

The repository has two parts, both built and verified:

- **Part 1 — the agent** (required): a scanned PDF becomes a source-grounded `DischargeSummaryDraft`, a set of review flags, and a full step trace.
- **Part 2 — learning from doctor edits** (stretch): a reflection loop turns a simulated clinician's edits into a measurable reward and improves the agent's prompts, with model weights frozen.

📹 **Demo video:** _‹TODO before submission — a live run on the patient, a step-trace walk-through, and a moment where the agent flags/escalates rather than guesses (task §5)›_  ·  📐 Design rationale: [`../design.md`](../design.md), [`../design_part2.md`](../design_part2.md)  ·  📝 Problem + dataset decode: [`../task.md`](../task.md)

---

## TL;DR

- **Loop.** A from-scratch finite-state agent, `INGEST → PLAN → (EXECUTE ⇄ REPLAN) → SELF_VERIFY → FINALIZE`, where re-planning branches on a discrete tool status (`ok / empty / conflict / error`) rather than running a fixed pipeline.
- **No fabrication.** Every field is a `ClinicalValue` that is either `sourced` (it carries a verbatim quote and a page citation) or it is `missing / pending / conflicting` and flagged. A Pydantic invariant rejects a `sourced` value with no evidence, and a deterministic citation check downgrades any quote it cannot find in the source.
- **Failures and conflicts.** Illegible handwriting stays `[ILLEGIBLE]` and is never guessed; a failed page read is kept distinct from a blank page; disagreeing sources are surfaced with both sides and escalated, never silently resolved.
- **Part 2 result.** One reflective prompt mutation moved the reward from **R = 0.847 → 0.851 (accepted)** with the **safety gate flat at 1.0** and faithfulness held. An ablation shows the reward **falls to 0.726** once the faithfulness axis is removed, so the metric resists the "get vaguer to look cheaper" exploit.
- **Tests.** **135** unit tests pass with no API key (every LLM call is mocked).

---

## Quickstart

```bash
cd discharge-summary-agent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

cp .env.example .env            # then set OPENROUTER_API_KEY=... in .env

# run the agent on the bundled patient (Patient 2)
.venv/bin/python -m discharge_agent.run --patient data/patient2.pdf --patient-id patient-2
```

Outputs land in `outputs/<patient-id>/`:

| File | What it is |
|---|---|
| `discharge_summary.json` | the structured draft; every value carries `status` + `evidence` + `confidence` |
| `discharge_summary.md` | human-readable draft with `[SOURCED] / [MISSING] / [PENDING] / [CONFLICT]` badges and source-page refs |
| `flags.md` | the clinician-review surface: conflicts, missing/pending data, safety escalations, omissions (severity-sorted) |
| `trace.jsonl` | the full step trace, one JSON line per step (`reasoning → action → inputs → result → next`) |

**Models (via OpenRouter, all swappable in `.env`):** vision/ingestion `anthropic/claude-haiku-4.5`; planning/extraction/reasoning `anthropic/claude-sonnet-4.6`. Part 2 adds a cross-family reviewer `google/gemini-3.1-flash-lite` and a reflector `anthropic/claude-sonnet-4.6`. API keys are read from the environment only and are never committed.

---

## Part 1 — How the agent works

### Pipeline at a glance

```mermaid
flowchart TD
    PDF[/"Scanned PDF bundle<br/>71 pages · ~15 documents"/] --> ING

    subgraph ING["INGEST · ingestion/"]
        direction LR
        R["rasterize @200dpi<br/>(PyMuPDF)"] --> V["vision read per page<br/>(claude-haiku-4.5)"] --> IDX["provenance index<br/>per line: ok / empty / error / illegible"]
    end

    ING --> PLAN["PLAN · agent/planner.py<br/>ordered plan: 10 sections →<br/>reconcile meds / dx / pending / dates → DDI check"]
    PLAN --> LOOP

    subgraph LOOP["EXECUTE ⇄ REPLAN · agent/loop.py + tools/"]
        EX["run next step<br/>→ ToolResult.status"] --> BR{"status?"}
        BR -->|ok| WR["write value + evidence"]
        BR -->|empty| MI["mark missing / pending + flag<br/>(never infer)"]
        BR -->|conflict| ES["record both sides + escalate"]
        BR -->|error| RT["bounded retry → flag<br/>(never crash)"]
        WR --> EX
        MI --> EX
        ES --> EX
        RT --> EX
    end

    LOOP --> SV

    subgraph SV["SELF_VERIFY · guardrails/"]
        direction LR
        G1["citation check<br/>(deterministic)"] --> G2["entailment gate<br/>(LLM)"] --> G3["anti-omission sweep<br/>(LLM)"] --> G4["conflict detection"] --> G5["critical-value<br/>+ DDI + med-stop"]
    end

    SV --> FIN["FINALIZE · output/"]
    FIN --> O1["discharge_summary.json"]
    FIN --> O2["discharge_summary.md<br/>(status badges + sources)"]
    FIN --> O3["flags.md (severity-sorted)"]
    FIN --> O4["trace.jsonl"]
```

### The agent loop (FSM)

A single agent with **deterministic control flow**; the LLM is confined to specific nodes (vision read, planning, extraction, the two verification gates). The five states:

- **INGEST** (`ingestion/`) rasterizes every page at 200 dpi, then has the vision model transcribe each page image into a **provenance index** with a per-line status of `ok / empty / error / illegible`. The agent **reads everything**, with no retrieval/RAG over the patient's own documents, because a retrieval miss here would be a dangerous omission.
- **PLAN** (`agent/planner.py`) emits an ordered, inspectable plan: extract the 10 sections, run the four reconciliation engines, then the drug-interaction check. Planning is LLM-driven with a deterministic fallback that guarantees full coverage even with no API key.
- **EXECUTE ⇄ REPLAN** (`agent/loop.py`, `tools/`) is the real loop. Every tool returns a `ToolResult` with a discrete **status**, and the REPLAN node branches on it. `ok` writes the value with its evidence. `empty` marks the field `missing`/`pending` and flags it, never inferring. `conflict` records both sides and **escalates**. `error` retries within a bounded budget, then flags the failure. A failed call is never treated as success.
- **SELF_VERIFY** (`guardrails/`) runs the no-fabrication / no-omission stack described below.
- **FINALIZE** (`output/`) assembles and renders the four artifacts.

**Control.** A hard step cap (`max_steps = 60`, counting LLM/tool calls) with a **graceful finalize**: at the cap the agent emits the partial draft with unfinished items marked `pending` and a budget flag, instead of throwing.

### The no-fabrication guardrail

Defense in depth, anchored on the data model:

1. **Schema invariant** (`schemas/`). Every value is a `ClinicalValue{value, status, evidence, confidence}`. A Pydantic validator **rejects** a `sourced` value that carries no evidence, and forbids a `missing` value from carrying content. "Missing" is a first-class, zero-cost outcome, not an error.
2. **Deterministic citation check** (`guardrails/citation.py`). Each cited `quote` must be a real substring of the page span it points to. A quote that does not verify is **downgraded to `pending`**, never dropped.
3. **Entailment gate** (`guardrails/entailment.py`, LLM). The quote must actually support the value, otherwise the value is downgraded. Skips gracefully when no key is set.
4. **Anti-omission sweep** (`guardrails/omission.py`, LLM). Independently re-reads the source for salient findings; anything not represented in the draft is flagged `omission`. This guards the dominant clinical error, for example a diabetes diagnosis present in the labs but absent from the summary.

The net effect: the agent can be wrong **by abstention** ("missing/pending, please review"), but it cannot be wrong **by invention**. The same field has three honest outcomes, all visible in the bundled run:

| Outcome | How it renders | Why |
|---|---|---|
| `sourced` | `[SOURCED] … — source: p.16` | a verbatim quote was found and verified |
| `missing` | `[MISSING]` + flag | `discharge_date` was not extractable from any page (trace status `empty`); the agent does not guess one |
| `pending` | `[PENDING]` + `ambiguous_date` flag | the admission date reads `06-2-26`; day/month order is ambiguous, so it is held for review rather than asserted |

### Failure and conflict handling

- **Illegible handwriting** becomes the literal token `[ILLEGIBLE]` at ingestion and is never resolved into a guessed drug or dose.
- **Failed read vs. blank page** are distinct statuses (`error` vs. `empty`). A vision timeout does not masquerade as an empty page, and it never crashes the run.
- **Conflicts are surfaced, not resolved.** When sources disagree on a single-valued field, both alternatives are recorded and the field is flagged at high severity for the clinician to adjudicate (`guardrails/conflict.py`, `tools/reconcile_*.py`).
- **Safety escalations are mandatory.** A critical-value detector ranges over the full source text for out-of-range labs and vitals, and medication reconciliation flags any **unexplained stop of a high-risk drug** (`guardrails/critical_value.py`, `tools/reconcile_meds.py`).

On the bundled patient these behaviors produce **79 review flags** (4 critical, 53 high). Among them: sodium 114 mmol/L and glucose 443 mg/dL flagged critical; `Inj- Meropenem` and the `LANTUS`/`ACTRAPID` insulins flagged as high-risk stops with no documented reason; and the record's "urinary tract infection" surfaced against source documents that say **acute / bilateral pyelonephritis**, a conflict the agent flags rather than silently picking a side.

### How the 10 Part-1 requirements are met

| # | Requirement | Where |
|---|---|---|
| 1 | Real plan / re-plan loop | `agent/loop.py` (REPLAN branches on `ToolResult.status`) |
| 2 | PDF ingestion | `ingestion/` (rasterize + vision + provenance) |
| 3 | No fabrication | `schemas/` invariant + `guardrails/citation,entailment` + abstention |
| 4 | Pending / missing data | `empty` branch + `reconcile_pending` + `missing`/`pending` statuses |
| 5 | Medication reconciliation | `tools/reconcile_meds.py` (flags unexplained changes) |
| 6 | Conflict handling | `tools/reconcile_dx,dates` + `guardrails/conflict.py` (flag, don't resolve) |
| 7 | Tools + decide when to call | `drug_interaction_lookup` + `escalate_flag` + critical-value detector |
| 8 | Robust failure handling | `execute_tool` never raises + REPLAN `error` retry → fallback → flag |
| 9 | Control / step cap | hard `max_steps` + graceful finalize |
| 10 | Observability | `trace/` JSONL (`reasoning → action → inputs → result → next`) |

---

## Generated drafts and step traces

The provided dataset is a **single patient bundle** (Patient 2: a 71-page scanned PDF that packs roughly 15 distinct hospital documents). The agent is patient-agnostic; any further bundle runs with `--patient <pdf> --patient-id <id>`. Because the provided set contains exactly one patient, [`outputs/patient-2/`](outputs/patient-2/) holds the committed draft and step trace for **every** patient in the set (the §4 "every patient" deliverable).

A trace is one JSON object per step. Two real lines (evidence arrays trimmed):

```jsonc
// the plan the agent committed to
{"state":"PLAN","action":"make_initial_plan",
 "inputs":{"steps":[{"action":"extract_section","section":"demographics"}, …,
                    {"action":"reconcile_medications"},{"action":"drug_interaction_lookup"}]},
 "result_status":"ok","result_summary":"16 planned step(s)","next_state":"EXECUTE_STEP"}

// abstention in action: a field that isn't in the source is left MISSING, not invented
{"state":"EXECUTE","action":"extract_section","inputs":{"section":"discharge_date"},
 "result_status":"empty","result_summary":"nothing extractable for 'discharge_date'",
 "next_state":"EXECUTE_STEP"}
```

A few representative `flags.md` lines from the same run:

```text
## CRITICAL (4)
- safety [sodium]:  sodium 114.0 mmol/L is low (critical).
- safety [glucose]: glucose 443.0 mg/dL is high (critical).
## HIGH (53)
- safety [LANTUS]:    HIGH-RISK medication stopped without documented reason (insulin, long-acting). (source: p.44)
- conflict [diagnoses]: source says 'Acute pyelonephritis' vs draft 'URINARY TRACT INFECTION'. (source: p.41)
```

---

## Part 2 — Learning from doctor edits

Part 2 closes the loop: it learns from the edits a clinician makes to a Part-1 draft, so future drafts need fewer corrections. The thing that improves is **not** the model (weights stay frozen) but a versioned **`PromptBook`** (prompt overrides) plus a **`Playbook`** (correction lessons). With no active PromptBook, Part 1 behaves exactly as before, a zero-risk default. Full spec: [`../design_part2.md`](../design_part2.md); usage: [`discharge_agent/learning/README.md`](discharge_agent/learning/README.md).

### The loop

```mermaid
flowchart TB
    classDef gen fill:#E8F0FE,stroke:#0077BB,color:#0B3A5E;
    classDef score fill:#FFF1E6,stroke:#EE7733,color:#7A3C10;
    classDef learn fill:#E6F5F2,stroke:#009988,color:#0A4D45;
    classDef good fill:#E9F7EF,stroke:#1E7E34,color:#14532D;
    classDef bad fill:#FDECEA,stroke:#CC3311,color:#7A1C10;

    subgraph GEN["① generate"]
        A["Run the agent with the<br/>current PromptBook<br/>→ draft (iteration k)"]:::gen
    end
    subgraph SCORE["② score the doctor's edits"]
        B["Simulated reviewer 'Dr. Aster'<br/>edits the draft → doctor_final"]:::score
        C["Reward scorer: compare draft ↔ doctor_final<br/>R(k) = safety_gate × weighted axes<br/>+ textual feedback"]:::score
        B --> C
    end
    subgraph LEARN["③ learn one lesson"]
        D["Reflector reads the feedback →<br/>one surgical prompt mutation<br/>on the weakest module"]:::learn
        E{"Gate:<br/>safety held AND<br/>reward increased?"}:::learn
        D --> E
    end

    A -->|"draft (iter k)"| B
    C -->|"R(k) + feedback"| D
    E -->|accept| F["PromptBook v(k+1)"]:::good
    E -->|reject| G["keep parent PromptBook"]:::bad
    F -.->|"④ next iteration"| A
    G -.->|"stop, or try another module"| A
```

**How to read it.** The agent runs with the current prompts (①); the hidden reviewer edits that draft and the reward scores those edits (②); the reflector turns the textual feedback into one prompt change, which must clear the safety-and-improvement gate (③); an accepted change becomes the next `PromptBook`, so the cycle repeats (④). The demo runs **one turn** of this cycle (k = 0 → 1); `--iters N` repeats it.

> All diagrams in this README are **Mermaid**. GitHub renders them inline. In VS Code, install the *Markdown Preview Mermaid Support* extension (or just view the file on GitHub) so they appear as diagrams rather than as code.

### Reward design [D1] — the centerpiece

The reward is scored on the **structured draft JSON** (not the rendered markdown), per section, through a **set-aligned diff**. List items are aligned draft↔reviewer by token-Jaccard similarity (τ = 0.8), and medications are aligned by **RxNorm ingredient**. Each item is then classified kept / modified / inserted / deleted.

```
R(section) = SAFETY_GATE × ( 0.45·faithfulness + 0.35·completeness + 0.20·(1 − edit_burden) )
R(draft)   = mean over sections                                              ∈ [0, 1]
```

- **`SAFETY_GATE ∈ {0, 1}`** is multiplicative and computed from the **deterministic** guardrails only. It is 0 if the candidate dropped any reviewer-confirmed critical/high catch. Safety is therefore strictly dominant: no amount of style gain can buy back a missed safety flag.
- **faithfulness** (0.45) rewards preserved clinical detail and penalizes hallucinated tokens, weighting dose/route/frequency higher for meds. It defeats "IV Meropenem 1 g q8h" → "antibiotics".
- **completeness** (0.35) is recall of **distinct** clinical facts, so only true duplicates are safe to drop. It defeats the dedup exploit.
- **edit_burden** (0.20) is the headline "less editing = higher reward" number: a character-normalized, set-aligned edit distance over values.

The scorer also returns **deterministic textual feedback** (per section, naming the dominant edit), and that text, not a bare scalar, is what the reflector reads. Feeding back language rather than a number is what makes the loop sample-efficient.

### Simulated reviewer [D2] — "Dr. Aster"

A hidden, consistent policy that maps `draft → doctor_final`. It is **hybrid**:

- **Deterministic safety/value edits** (frozen policy `aster-v1`) restore the critical omissions and conflicts keyed to ground truth (uncontrolled T2DM / DKA; "UTI" → acute/bilateral pyelonephritis; the dropped insulin and meropenem; the resolved urine culture), and fix ambiguous dates. "Restore" means ensure the **flag fires** or promote the value to `pending`, never assert un-quotable content as fact.
- **Per-section LLM style edits** use `google/gemini-3.1-flash-lite`, a **different model family** from the Claude agent and reflector, to blunt the "reviewer is the target" circularity. Calls are per-section so the response cache isolates unchanged sections (no cross-section noise), and temperature 0 with a frozen prompt makes the reviewer reproducible.

The learner only ever sees `(draft, doctor_final)` JSON; it never imports the reviewer's policy.

### Learning mechanism [D3]

Reflexion-style correction memory plus **one** GEPA-style surgical prompt mutation, using `anthropic/claude-sonnet-4.6`:

1. pick the **weakest section** from the reward breakdown;
2. propose **one** surgical rewrite of that module's prompt, within a length budget of `max(1.10×, +160 chars)`, with no rigid quotas and a **fallback to the prior prompt** on any degeneracy;
3. write it into the `PromptBook`, **re-run the real agent**, and re-score.

The **gate** accepts the mutation only if the frozen deterministic safety suite still holds, the candidate's own safety gate is 1.0, and `R1 > R0`. Otherwise it rolls back.

Why this family and not RL or DPO: the signal is sparse, delayed, and tiny (one patient), and weight updates could silently erode the no-fabrication behavior. Prompt evolution keeps weights frozen and every lesson auditable to the edit that taught it. The full comparison is in `design_part2.md`.

### Results [D4]

One reflective mutation on the bundled patient, scored before and after:

![Part-2 learning-loop results: before/after reward axes, the two-point improvement curve, and the faithfulness-blind ablation](docs/figures/part2_results.png)

**Figure 1. Part-2 learning-loop results on Patient 2.** (A) Reward axes before vs. after the mutation; the safety gate stays at 1.0 and faithfulness holds. (B) The two-point improvement curve (`--iters N` extends it). (C) Re-scoring the baseline draft with the faithfulness axis removed drops the reward from 0.847 to 0.726 and collapses the targeted section from 0.42 to 0.02, the evidence that the metric resists gaming.

| Metric | Baseline (R0) | After mutation (R1) | Δ |
|---|---|---|---|
| **R_total** | 0.847 | **0.851** | **+0.004** |
| safety_gate | 1.000 | 1.000 | 0.000 |
| faithfulness | 0.995 | 0.995 | +0.000 |
| completeness | 0.731 | 0.736 | +0.005 |
| edit_burden (↓ better) | 0.283 | 0.272 | −0.011 |

The reflector diagnosed that `extract.hospital_course` was emitting **raw note fragments** instead of clinician-style facts, and rewrote that one prompt. The section's reward rose **+0.071** (0.423 → 0.494) and nothing else regressed. The **anti-gaming ablation** (re-scoring the baseline with faithfulness removed) is free, with no extra LLM call, and shows the reward falling by **0.121**, which confirms the faithfulness axis is load-bearing.

### Run Part 2

```bash
# single-mutation before/after on Patient 2 (defaults: --iters 1, --from-existing)
.venv/bin/python -m discharge_agent.learning.run_learning

# regenerate Figure 1 from the latest artifacts (no LLM calls)
.venv/bin/python scripts/make_readme_figures.py
```

Artifacts land in `artifacts/learning_<timestamp>/` (`report.md`, `history.json`, `scores.png`, and per-iteration drafts / rewards / diffs). `--from-existing` reuses the committed Part-1 draft as iteration 0, so the baseline costs zero LLM calls.

---

## Testing and verification

```bash
.venv/bin/python -m pytest -q       # 135 tests, no API key needed (LLMs mocked)
```

The suite pins the safety-critical behaviors: extraction **downgrades a faked quote to `pending`**; `reconcile_medications` flags a **stopped insulin with no reason**; `reconcile_dates` flags `2/6/26` as ambiguous; `critical_value_detector` flags the Na/glucose extremes; the loop **finalizes gracefully** on injected tool errors and at the step cap. For Part 2, the reward's **safety gate zeros on a planted missed flag**, completeness allows dropping only duplicates, and the gate rejects a safety-regressing candidate.

---

## Repository layout

```
discharge_agent/
  run.py              CLI entrypoint (patient-agnostic)
  config.py           models, caps, thresholds (env-driven)
  schemas/            ClinicalValue, Evidence, Demographics, MedicationEntry, DischargeSummaryDraft, ProvenanceIndex, RunState, TraceEvent
  llm/                OpenRouter client (text, vision, structured, retries, response cache)
  knowledge/          mock RxNorm/drug map, abbreviations, DDI db, critical-value thresholds
  ingestion/          rasterize + vision read + provenance index
  tools/              extraction + reconciliation engines + DDI + escalate
  guardrails/         citation · entailment · anti-omission · conflict · critical-value
  agent/              loop (FSM) + planner + state mapping
  trace/  output/     JSONL trace writer · JSON / markdown / flags renderers
  promptbook.py       Part-2 prompt registry + shim (absent ⇒ Part 1 unchanged)
  learning/           Part 2: diff · reward · reviewer (+policy) · reflector · gate · evaluate · run_learning
data/patient2.pdf     the provided patient bundle
docs/figures/         README figures (regenerated by scripts/make_readme_figures.py)
outputs/patient-2/    committed draft + flags + trace
tests/                135 unit tests (LLMs mocked)
```

---

## Limitations

- **N = 1.** The Part-2 result is a single patient and a single mutation. The multi-iteration curve is wired (`--iters N`) but not run, to stay credit-conscious; panel B is honestly two points.
- **The reward is distance-to-this-reviewer.** "Improvement" means closer to Dr. Aster's policy, not proven clinical correctness, so the ceiling is the reviewer's quality. The cross-family reviewer only partially mitigates a shared blind spot; real clinician edits are what would break the circularity.
- **Only Patient 2 was provided.** The submission asks for drafts and traces for every patient and a demo on at least two; the pipeline is ready for more bundles, but the rest of the set is not in hand.
- **Handwriting recall is model-bounded.** Illegible regions are flagged rather than guessed, so the failure mode is safe (abstention), but recall on the worst pages depends on the vision model.
- **Mocked external tools.** The DDI database and the RxNorm subset are mocks, per the assignment's allowance; the interfaces are clean for a real RxNav / DDI service.
- **Non-regression is not a safety proof.** The gate proves no regression on *known* catches; with one patient it cannot prove the absence of novel failures.

## What I'd do with more time

- Collect **real clinician edits** to replace the simulated reviewer and break the imitation ceiling.
- Run the **multi-iteration Pareto curve** over a **held-out set of patients** for true before/after generalization.
- Add a **dual-pass vision read** (two transcriptions; agreement raises confidence) to lift handwriting recall safely.
- Add a measured faithfulness score (FActScore / Ragas style) so "no fabrication" carries a number, and wire OpenTelemetry / Langfuse tracing.

---

*Design docs: [`../design.md`](../design.md) · [`../design_part2.md`](../design_part2.md). Part-2 usage: [`discharge_agent/learning/README.md`](discharge_agent/learning/README.md).*
