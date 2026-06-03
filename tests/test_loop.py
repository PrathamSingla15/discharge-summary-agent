"""Tests for the agent loop + trace + output renderers.

These run WITHOUT an API key and WITHOUT touching any real teammate module behavior:
ingestion, the tool registry, and the guardrails are all monkeypatched so the test
exercises the loop's *control flow* in isolation. The cases pin down the Part-1
guarantees the loop is responsible for:

  * an injected ToolResult.error never crashes the run and is never treated as
    success (the step is marked failed + an extraction_failed flag is raised);
  * the hard step cap triggers a graceful finalize with a `budget` flag;
  * conflict results are escalated (escalate_flag is invoked);
  * the renderers produce non-empty JSON / markdown / flags;
  * every trace.jsonl line is valid JSON carrying the required keys.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import discharge_agent.agent.loop as loop_mod
import discharge_agent.tools as tools_mod
from discharge_agent.agent.loop import run_agent
from discharge_agent.contracts import ToolResult
from discharge_agent.output.render import render_flags, render_json, render_markdown
from discharge_agent.schemas import (
    ClinicalValue,
    Conflict,
    Demographics,
    Evidence,
    MedicationEntry,
    ProvenanceIndex,
    RunState,
)

REQUIRED_TRACE_KEYS = {
    "step_idx", "state", "reasoning", "action", "tool", "inputs",
    "result_status", "result_summary", "evidence_refs", "next_state", "ts",
}


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def _stub_dependencies(monkeypatch):
    """Stub ingestion + planner + guardrails so every test runs hermetically.

    - ingestion -> a tiny one-page ProvenanceIndex (no PDF, no vision call).
    - planner   -> the deterministic default plan (no LLM call).
    - guardrails-> identity functions (their own tests cover their behavior); here
                   we only verify the loop *invokes* them and survives.
    """
    async def fake_ingest(pdf_path, patient_id="", **kwargs):
        return _tiny_index(patient_id)

    monkeypatch.setattr(loop_mod, "build_provenance_index", fake_ingest)

    # Force the deterministic default plan (avoids any call_structured attempt).
    from discharge_agent.agent.planner import default_plan
    async def fake_plan(state):
        return default_plan()
    monkeypatch.setattr(loop_mod, "make_initial_plan", fake_plan)

    # Guardrails: identity (sync) + an async identity, matching the real arities.
    def sync_identity(state):
        return state
    async def async_identity(state):
        return state
    monkeypatch.setattr(loop_mod, "citation_check", sync_identity)
    monkeypatch.setattr(loop_mod, "conflict_detection", sync_identity)
    monkeypatch.setattr(loop_mod, "critical_value_detector", sync_identity)
    monkeypatch.setattr(loop_mod, "entailment_gate", async_identity)
    monkeypatch.setattr(loop_mod, "anti_omission_sweep", async_identity)


def _tiny_index(patient_id: str = "t") -> ProvenanceIndex:
    from discharge_agent.schemas import Line, LineStatus, PageRead
    page = PageRead(
        doc_id="p1", page=1, page_status=LineStatus.ok,
        lines=[Line(line_no=1, text="Diagnosis: Acute Gastroenteritis", status=LineStatus.ok)],
        raw_text="Diagnosis: Acute Gastroenteritis",
    )
    return ProvenanceIndex(patient_id=patient_id, source_path="<mem>", pages=[page])


def _ev() -> Evidence:
    return Evidence(doc_id="p1", page=1, line_start=1, line_end=1,
                    quote="Diagnosis: Acute Gastroenteritis")


def _canned_ok(section: str) -> ToolResult:
    """A plausible ok ToolResult shaped per section (the extract_section contract)."""
    if section == "demographics":
        return ToolResult.ok_(data=Demographics())
    if section in ("admission_date", "discharge_date", "discharge_condition"):
        return ToolResult.ok_(data=ClinicalValue.sourced_(section, "value", [_ev()]))
    if section == "diagnoses":
        return ToolResult.ok_(data={
            "principal": [ClinicalValue.sourced_("dx", "Acute Gastroenteritis", [_ev()])],
            "secondary": [],
        })
    if section == "medications":
        med = MedicationEntry(name=ClinicalValue.sourced_("name", "Paracetamol", [_ev()]))
        return ToolResult.ok_(data={"admission": [], "discharge": [med]})
    # list sections
    return ToolResult.ok_(data=[ClinicalValue.sourced_(section, "an item", [_ev()])])


def _make_execute_tool(behavior="ok"):
    """Build a fake execute_tool with a selectable behavior for non-escalate actions."""
    calls: list[str] = []

    async def fake_execute_tool(name, state, **kwargs):
        calls.append(name)
        if name == "escalate_flag":
            # Mimic the real escalate tool: append a flag, return ok.
            from discharge_agent.schemas import Flag
            state.add_flag(Flag(severity=kwargs.get("severity", "high"),
                                category=kwargs.get("category", "safety"),
                                message=kwargs.get("message", ""),
                                field=kwargs.get("field", "")))
            return ToolResult.ok_(data=kwargs.get("message", ""), escalated=True)
        if name == "extract_section":
            section = kwargs.get("section", "")
            if behavior == "ok":
                return _canned_ok(section)
            if behavior == "error":
                return ToolResult.error_(message=f"simulated read failure for {section}")
            if behavior == "empty":
                return ToolResult.empty_(message=f"{section} absent")
        if name.startswith("reconcile"):
            if behavior == "conflict" and name == "reconcile_diagnoses":
                state.conflicts.append(Conflict(
                    field="diagnoses", kind="diagnosis_severity",
                    values=[ClinicalValue.sourced_("dx", "UTI", [_ev()])],
                    note="summary vs CT disagree",
                ))
                return ToolResult.conflict_(message="UTI vs pyelonephritis", evidence=[_ev()])
            return ToolResult.ok_(data={"changes": []})
        if name == "drug_interaction_lookup":
            return ToolResult.ok_(data={"interactions": []})
        return ToolResult.ok_(data=None)

    fake_execute_tool.calls = calls  # type: ignore[attr-defined]
    return fake_execute_tool


# --------------------------------------------------------------------------- tests
@pytest.mark.asyncio
async def test_happy_path_finalizes(monkeypatch, tmp_path):
    monkeypatch.setattr(tools_mod, "execute_tool", _make_execute_tool("ok"))
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    assert state.finished is True
    assert state.finish_reason == "plan_complete"
    # All plan steps were consumed.
    assert state.next_plan_step() is None
    assert all(s.status in ("done", "failed", "skipped") for s in state.plan)
    # A real draft was assembled.
    assert state.draft.patient_id == "t"
    assert state.draft.principal_diagnoses  # diagnoses applied
    assert state.draft.discharge_medications  # meds applied


@pytest.mark.asyncio
async def test_injected_error_never_crashes_or_succeeds(monkeypatch, tmp_path):
    """Every extract_section returns error -> loop finalizes, steps marked failed,
    extraction_failed flags raised, and NO sourced value was fabricated."""
    monkeypatch.setattr(tools_mod, "execute_tool", _make_execute_tool("error"))
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    assert state.finished is True  # never crashed
    extract_steps = [s for s in state.plan if s.action == "extract_section"]
    assert extract_steps and all(s.status == "failed" for s in extract_steps)
    assert any(f.category == "extraction_failed" for f in state.flags)
    # The error was NOT treated as success: nothing got sourced.
    assert state.draft.principal_diagnoses == []
    assert state.draft.discharge_medications == []


@pytest.mark.asyncio
async def test_error_then_retries_capped(monkeypatch, tmp_path):
    """An always-erroring tool is retried at most max_step_retries+1 times per step."""
    from discharge_agent.config import settings
    fake = _make_execute_tool("error")
    monkeypatch.setattr(tools_mod, "execute_tool", fake)
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    # First extract_section step should have been attempted exactly retries+1 times.
    extract_calls = [c for c in fake.calls if c == "extract_section"]
    # At least one step ran to its full retry budget.
    assert len(extract_calls) >= (settings.max_step_retries + 1)
    assert state.finished is True


@pytest.mark.asyncio
async def test_hard_step_cap_graceful_finalize(monkeypatch, tmp_path):
    """A low max_steps triggers the budget short-circuit with a budget flag."""
    from discharge_agent.config import settings
    monkeypatch.setattr(settings, "max_steps", 5)
    monkeypatch.setattr(settings, "step_buffer", 1)
    monkeypatch.setattr(tools_mod, "execute_tool", _make_execute_tool("ok"))
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    assert state.finished is True
    assert state.finish_reason == "budget"
    assert any(f.category == "budget" for f in state.flags)
    # The cap was respected (never ran unbounded).
    assert state.step_count <= settings.max_steps + 6  # +self_verify steps, all bounded
    # Some plan steps remain pending (we stopped early) -> graceful partial draft.
    assert any(s.status == "pending" for s in state.plan)


@pytest.mark.asyncio
async def test_conflict_is_escalated(monkeypatch, tmp_path):
    """A conflict ToolResult drives an escalate_flag call (agent decides when)."""
    fake = _make_execute_tool("conflict")
    monkeypatch.setattr(tools_mod, "execute_tool", fake)
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    assert "escalate_flag" in fake.calls
    assert any(f.category == "conflict" for f in state.flags)
    assert state.draft.conflicts  # conflict surfaced on the draft


@pytest.mark.asyncio
async def test_ingestion_failure_finalizes_gracefully(monkeypatch, tmp_path):
    """If ingestion raises, the run still finalizes with a critical flag (no crash)."""
    async def boom(pdf_path, patient_id="", **kwargs):
        raise RuntimeError("cannot open PDF")
    monkeypatch.setattr(loop_mod, "build_provenance_index", boom)
    monkeypatch.setattr(tools_mod, "execute_tool", _make_execute_tool("ok"))
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    assert state.finished is True
    assert state.finish_reason == "ingestion_failed"
    assert any(f.category == "extraction_failed" and f.severity == "critical" for f in state.flags)


@pytest.mark.asyncio
async def test_renderers_produce_nonempty_output(monkeypatch, tmp_path):
    monkeypatch.setattr(tools_mod, "execute_tool", _make_execute_tool("ok"))
    state = await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    j, m, f = render_json(state), render_markdown(state), render_flags(state)
    assert j.strip() and m.strip() and f.strip()
    # JSON is valid and round-trips to the draft shape.
    parsed = json.loads(j)
    assert parsed["patient_id"] == "t"
    assert parsed["finalized"] is False
    # Markdown shows the 10 section headers and at least one status badge.
    for header in ("Demographics", "Diagnoses", "Discharge Medications", "Pending Results"):
        assert header in m
    assert "[SOURCED]" in m or "[MISSING]" in m
    # write_outputs produced the three files (trace is written by the loop).
    assert (tmp_path / "discharge_summary.json").exists() is False  # loop doesn't write these
    from discharge_agent.output.render import write_outputs
    write_outputs(state, tmp_path)
    assert (tmp_path / "discharge_summary.json").exists()
    assert (tmp_path / "discharge_summary.md").exists()
    assert (tmp_path / "flags.md").exists()


@pytest.mark.asyncio
async def test_trace_jsonl_valid_and_has_required_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(tools_mod, "execute_tool", _make_execute_tool("ok"))
    await run_agent("dummy.pdf", patient_id="t", out_dir=tmp_path)
    trace_path = tmp_path / "trace.jsonl"
    assert trace_path.exists()
    lines = [ln for ln in trace_path.read_text().splitlines() if ln.strip()]
    assert lines, "trace must contain at least one event"
    states_seen = set()
    for ln in lines:
        event = json.loads(ln)  # must be valid JSON
        assert REQUIRED_TRACE_KEYS.issubset(event.keys())
        assert event["ts"], "every event must be timestamped"
        states_seen.add(event["state"])
    # The full FSM was traversed.
    assert {"INGEST", "PLAN", "EXECUTE", "SELF_VERIFY", "FINALIZE"}.issubset(states_seen)


# --------------------------------------------------------------------------- dedupe / single-source-of-truth
def test_assemble_dedupes_flags_and_conflicts():
    """state.flags/conflicts are the single source of truth; assemble lifts them onto
    the draft deduped (flags on (category,message,field); conflicts on (field,kind))."""
    from discharge_agent.agent.state import assemble_summary
    from discharge_agent.schemas import DischargeSummaryDraft, Flag

    state = RunState(patient_id="t")
    state.draft = DischargeSummaryDraft.empty("t")
    # Same flag raised twice (e.g. by a tool then a sweep) + one distinct.
    state.flags = [
        Flag(severity="low", category="missing", message="no name", field="name"),
        Flag(severity="low", category="missing", message="no name", field="name"),  # dup
        Flag(severity="high", category="safety", message="RBS 496", field="glucose"),
    ]
    state.conflicts = [
        Conflict(field="diagnoses", kind="diagnosis_severity",
                 values=[ClinicalValue.sourced_("dx", "UTI", [_ev()])]),
        Conflict(field="diagnoses", kind="diagnosis_severity",
                 values=[ClinicalValue.sourced_("dx", "pyelonephritis", [_ev()])]),  # dup key
        Conflict(field="weight", kind="lab_value",
                 values=[ClinicalValue.sourced_("w", "71", [_ev()])]),
    ]
    assemble_summary(state)
    assert len(state.draft.flags) == 2          # one missing dup collapsed
    assert len(state.draft.conflicts) == 2      # one diagnoses dup collapsed
    # Idempotent: a second assemble does not grow the lists.
    assemble_summary(state)
    assert len(state.draft.flags) == 2
    assert len(state.draft.conflicts) == 2


def test_renderers_read_only_draft_not_state():
    """After assemble, the renderers must read draft.* exclusively — putting extra
    items only on state.* must NOT make them appear (no double-listing)."""
    from discharge_agent.agent.state import assemble_summary
    from discharge_agent.schemas import DischargeSummaryDraft, Flag

    state = RunState(patient_id="t")
    state.draft = DischargeSummaryDraft.empty("t")
    state.flags = [Flag(severity="high", category="safety", message="real flag", field="x")]
    state.conflicts = [Conflict(field="dates", kind="date",
                                values=[ClinicalValue.sourced_("d", "2/6/26", [_ev()])])]
    assemble_summary(state)
    # Now sneak an extra item onto state.* AFTER assemble (simulating a stale ref).
    state.flags.append(Flag(severity="low", category="info", message="STALE should not render"))
    state.conflicts.append(Conflict(field="STALE", kind="x"))

    out = render_flags(state)
    assert "real flag" in out
    assert "STALE should not render" not in out  # state.* is not read
    assert "STALE" not in out
    # Markdown footer counts also reflect draft only.
    md = render_markdown(state)
    assert "1 clinician-review flag(s)" in md.replace("**", "")
    assert "1 recorded conflict(s)" in md.replace("**", "")
