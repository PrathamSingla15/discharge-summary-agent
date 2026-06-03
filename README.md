# Discharge Summary Agent (Part 1)

An **agentic AI** that reads a patient's messy, scanned source-note PDFs and produces a **structured, clinically-safe
discharge-summary _draft for clinician review_**. The overriding design goal is **clinical safety: never fabricate and
never silently omit — flag the unknown.**

> This is Part 1 (the required agent). Part 2 (learning from doctor edits) is intentionally out of scope; the Part-1
> `DischargeSummaryDraft` + step trace are designed to be its future inputs.

Full design rationale (with research citations) is in **`../design.md`**; the problem + dataset decode is in **`../task.md`**.

---

## Quickstart

```bash
cd discharge-summary-agent
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# add your key (kept out of git)
cp .env.example .env          # then edit .env and set OPENROUTER_API_KEY=...

# run on a patient PDF
.venv/bin/python -m discharge_agent.run --patient "../patient 2 (1).pdf" --patient-id patient-2
```

Outputs are written to `outputs/<patient-id>/`:
- `discharge_summary.json` — the structured draft (every value carries status + evidence + confidence)
- `discharge_summary.md` — human-readable draft with `[SOURCED]/[MISSING]/[PENDING]/[CONFLICT]` badges + source page refs
- `flags.md` — clinician-review surface: conflicts, missing/pending, safety escalations, omissions
- `trace.jsonl` — the full step trace (`reasoning → action → inputs → result → next`)

**Models (via OpenRouter):** vision/ingestion = `anthropic/claude-haiku-4.5`; planning/extraction/reasoning =
`anthropic/claude-sonnet-4.6`. Both are swappable in `.env` (`VISION_MODEL`, `GEN_MODEL`). API keys are read from the
environment only and never committed.

---

## How it works (architecture)

A **single-agent, from-scratch finite-state loop** — deterministic control flow, the LLM confined to specific nodes:

```
INGEST → PLAN → ( EXECUTE_STEP → REPLAN )* → SELF_VERIFY → FINALIZE
```

- **INGEST** (`ingestion/`): rasterize every page (PyMuPDF) → **Claude-haiku vision** reads each page image into a
  **provenance index** with per-line status `ok | empty | error | illegible`. We **read everything — no RAG over the
  patient's own documents** (a retrieval miss would be a dangerous omission). Illegible regions become `[ILLEGIBLE]`,
  never a guess; `empty` (blank page) and `error` (failed read) are kept distinct.
- **PLAN** (`agent/planner.py`): the planner emits an ordered, inspectable plan (extract the 10 sections → reconcile
  meds/diagnoses/pending/dates → drug-interaction check). LLM-driven with a deterministic fallback that guarantees
  coverage.
- **EXECUTE → REPLAN** (`agent/loop.py`, `tools/`): every tool returns a `ToolResult` with a discrete
  **status (`ok | empty | conflict | error`)**, and the REPLAN node **branches on that status** — that is what makes this
  a real re-plan loop rather than a hardcoded pipeline:
  - `ok` → write the value (with evidence); `empty` → mark `missing`/`pending` + flag (never infer);
  - `conflict` → record both sides + **escalate** (agent-decided); `error` → bounded retry → mark failed + flag
    (**never crash, never treat a failed call as success**).
- **SELF_VERIFY** (`guardrails/`): the no-fabrication/no-omission stack (below).
- **FINALIZE** (`output/`): assemble + render the four artifacts.

**Control:** a hard step cap (`MAX_STEPS`, default 60, counting LLM/tool calls) with **graceful finalize** — at the cap
the agent emits the partial draft with unfinished items marked `pending` + a budget flag, rather than throwing.

### The no-fabrication / no-omission guardrails (`guardrails/`)
Defense-in-depth, run in SELF_VERIFY:
1. **Schema invariant** (`schemas/`) — every value is a `ClinicalValue{value, status, evidence, confidence}`; a `sourced`
   value **without evidence is structurally rejected** by a Pydantic validator. "Missing" is a first-class, zero-cost outcome.
2. **Deterministic citation check** — each cited `quote` must be a real substring of the cited source span; mis-attributed
   evidence is **downgraded to `pending`**, never dropped.
3. **Entailment gate** (LLM) — the cited quote must actually support the value, else downgrade. Degrades gracefully if no LLM.
4. **Anti-omission sweep** (LLM) — independently extract salient findings from the source; anything not represented in the
   draft is flagged `omission` (guards the dominant clinical error — e.g. a diabetes diagnosis present in labs but absent
   from the summary).
5. **Conflict detection** — surface disagreeing values; **flag, never resolve**.
6. **Critical-value detector** — Na/K/glucose/creatinine/CRP/BP thresholds + drug-interaction hits + unexplained
   high-risk med stops → mandatory **safety escalation** (surfaced, not buried).

### Tools & reconciliation (`tools/`)
`read_document`, `extract_section`, `reconcile_medications` (RxNorm-subset ingredient diff → added/stopped/changed +
flag unexplained), `reconcile_diagnoses` (UTI-vs-pyelonephritis kind/severity + omission), `reconcile_pending`
(pending↔resolved, e.g. "culture awaited" vs a later negative result), `reconcile_dates` (DD/MM-vs-MM/DD ambiguity,
impossible/out-of-order), `drug_interaction_lookup` (mock external DDI DB), `escalate_flag`. The agent **decides when**
to call the DDI lookup and escalation; reconciliation engines are always run.

---

## How the 10 Part-1 hard requirements are met
| # | Requirement | Where |
|---|---|---|
| 1 | Real plan/re-plan loop | `agent/loop.py` (REPLAN branches on `ToolResult.status`) |
| 2 | PDF ingestion | `ingestion/` (rasterize + vision + provenance) |
| 3 | No fabrication | `schemas/` invariant + `guardrails/citation,entailment` + abstention |
| 4 | Pending / missing | `empty` branch + `reconcile_pending` + `missing/pending` statuses |
| 5 | Medication reconciliation | `tools/reconcile_meds.py` (flag unexplained changes) |
| 6 | Conflict handling | `tools/reconcile_dx,dates` + `guardrails/conflict.py` (flag, don't resolve) |
| 7 | Tools + decide when | `drug_interaction_lookup` + `escalate_flag` (+ critical-value detector) |
| 8 | Robust failure handling | `execute_tool` timeout/never-raise + REPLAN `error` retry→fallback→flag |
| 9 | Control / step cap | hard `MAX_STEPS` + graceful finalize |
| 10 | Observability | `trace/` JSONL (`reasoning→action→inputs→result→next`) |

---

## Testing & verification
```bash
.venv/bin/python -m pytest -q      # 60 unit tests, no API key needed (LLM mocked)
```
The unit suite covers the safety-critical behaviors with mocks, including: extraction **downgrades a value with a fake
quote to `pending`** (no fabrication); `reconcile_medications` flags a **stopped insulin with no documented reason**;
`drug_interaction_lookup` returns **ondansetron + tramadol = major**; `reconcile_dates` flags **`2/6/26` as ambiguous**;
`citation_check` downgrades an unverifiable value; `critical_value_detector` flags **RBS 496 / Na 124** and a documented
hypotension; the loop **finalizes gracefully on injected tool errors and at the step cap**; the trace is valid JSONL.

**End-to-end (no key):** the pipeline runs over the real 71-page Patient 2 PDF — all pages rasterize, vision reads fail
**gracefully**, the loop runs to FINALIZE, and **nothing is fabricated** (sourced=0; every field `missing` + flagged).
This proves robustness, control, and the no-fabrication guarantee even with zero readable content.

**End-to-end (live, needs key) — required for the full demo:** with `OPENROUTER_API_KEY` set in `.env`, run the
Quickstart command. Vision then reads the pages and the draft should surface (as flags with source pages, not
fabrications): the **diabetes omission**, **UTI vs acute pyelonephritis** conflict, the **pending→resolved urine
culture**, **insulin dropped despite RBS 496**, and **missing/ambiguous dates & dosages**. Re-runs are cheap and
replayable via the on-disk response cache (`.cache/`).

---

## Repository layout
```
discharge_agent/
  run.py            CLI entrypoint (patient-agnostic)
  config.py         settings (models, caps, thresholds) — env-driven
  contracts.py      ToolResult / ToolStatus
  schemas/          ClinicalValue, Evidence, Demographics, MedicationEntry, DischargeSummaryDraft, ProvenanceIndex, RunState, TraceEvent
  llm/              OpenRouter client (text, vision, structured, retries, response cache)
  knowledge/        mock RxNorm/drug map, abbreviations, DDI db, critical-value thresholds
  ingestion/        rasterize + vision read + provenance index
  tools/            registry + extraction + reconciliation engines + DDI + escalate
  guardrails/       citation / entailment / anti-omission / conflict / critical-value / injection
  agent/            loop (FSM) + planner + state mapping
  trace/  output/   JSONL trace writer · JSON/markdown/flags renderers
tests/              60 unit tests (LLM mocked)
```

---

## Limitations & what I'd do with more time
- **Live validation pending an API key.** All logic is unit-tested with mocks and the pipeline is e2e-verified without a
  key; the live extraction quality on real content still needs a keyed run.
- **Handwriting OCR is model-bounded.** Illegible content is honestly flagged, not guessed, but recall on the worst
  handwritten pages depends on the vision model. A dual-pass (two reads, agreement = confidence) is designed as an enhancement.
- **Logical-document grouping is best-effort** (per-page provenance is authoritative, so this never affects correctness).
- **Mocked external tools** (DDI / RxNorm subset) per the assignment's allowance; the interfaces are clean so real RxNav /
  a DDI service drop in.
- **Enhancements not yet built:** full multi-pass Chain-of-Verification, off-the-shelf clinical-NLI comparison,
  OpenTelemetry/Langfuse tracing, and the layered faithfulness eval (FActScore/Ragas) for a measured no-fabrication score.
- **Only Patient 2 is provided**, but the demo/submission expect ≥2 patients; the CLI is patient-agnostic, so additional
  patient PDFs drop in directly.
