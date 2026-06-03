"""Tests for the tool suite + reconciliation engines.

All run WITHOUT an API key: every tool that calls the LLM is monkeypatched at the
module where it is *used* (each tool does `from discharge_agent.llm import ...`, so the
name is bound in the tool's own module namespace). The cases pin the contracts that
matter for clinical safety:

  * execute_tool turns ANY tool failure into ToolResult.error_ — no exception escapes,
    and an unknown tool / timeout is reported, never silently succeeds (Req 8, 9).
  * medication reconciliation flags a STOPPED insulin with no documented reason as a
    high-severity safety change (the 'insulin dropped despite RBS 496' case, Req 5/7).
  * the mock DDI lookup surfaces a real interaction (ondansetron + tramadol, Req 7).
  * date reconciliation flags an ambiguous DD/MM-vs-MM/DD date and never commits to a
    single parse (Req 6).
  * extraction attaches verified evidence and abstains (missing) when a field is absent,
    and downgrades a value whose quote can't be verified (no-fabrication, Req 3).
  * the resolved-vs-pending and diagnosis-omission engines surface the named conflicts.
"""
from __future__ import annotations

import asyncio

import pytest

from discharge_agent.contracts import ToolResult, ToolStatus
from discharge_agent.schemas import (
    ClinicalValue,
    Evidence,
    Line,
    LineStatus,
    MedicationEntry,
    PageRead,
    ProvenanceIndex,
    RunState,
)
from discharge_agent.tools import execute_tool


# --------------------------------------------------------------------------- fixtures / helpers
def _page(doc_id: str, page: int, lines: list[str]) -> PageRead:
    line_objs = [Line(line_no=i + 1, text=t, status=LineStatus.ok) for i, t in enumerate(lines)]
    return PageRead(doc_id=doc_id, page=page, page_status=LineStatus.ok,
                    lines=line_objs, raw_text="\n".join(lines))


def _state(pages: list[PageRead] | None = None) -> RunState:
    prov = ProvenanceIndex(patient_id="patient2", pages=pages or [])
    return RunState(patient_id="patient2", provenance=prov)


def _ev(doc_id: str, page: int, line: int, quote: str) -> Evidence:
    return Evidence(doc_id=doc_id, page=page, line_start=line, line_end=line, quote=quote)


def _med(name: str, *, dose: str | None = None, route: str | None = None, freq: str | None = None,
         phase: str = "admission", reason: bool = False, ev: Evidence | None = None) -> MedicationEntry:
    """Build a MedicationEntry by hand (name sourced if evidence given, else pending)."""
    if ev is not None:
        name_cv = ClinicalValue.sourced_("name", name, [ev])
    else:
        name_cv = ClinicalValue.pending_("name", value=name)

    def fld(label, val):
        return ClinicalValue.sourced_(label, val, [ev]) if (val and ev) else (
            ClinicalValue.pending_(label, value=val) if val else ClinicalValue.missing_(label))

    return MedicationEntry(
        name=name_cv, dose=fld("dose", dose), route=fld("route", route),
        frequency=fld("frequency", freq), reason_documented=reason, source_phase=phase)  # type: ignore[arg-type]


# =========================================================================== (a) registry robustness
async def test_execute_tool_wraps_raising_tool(monkeypatch):
    """A deliberately-raising handler must come back as error_, not propagate."""
    from discharge_agent.tools import registry

    async def boom(state, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setitem(registry.TOOL_REGISTRY, "boom", boom)
    res = await execute_tool("boom", _state())
    assert isinstance(res, ToolResult)
    assert res.status == ToolStatus.error
    assert "kaboom" in res.message


async def test_execute_tool_unknown_name_is_error():
    res = await execute_tool("does_not_exist", _state())
    assert res.status == ToolStatus.error
    assert "unknown tool" in res.message


async def test_execute_tool_timeout_is_error(monkeypatch):
    """A hanging tool is cancelled and reported as error_, never hangs the loop."""
    from discharge_agent.config import settings
    from discharge_agent.tools import registry

    monkeypatch.setattr(settings, "tool_timeout_s", 0.05)

    async def slow(state, **kwargs):
        await asyncio.sleep(5)
        return ToolResult.ok_()

    monkeypatch.setitem(registry.TOOL_REGISTRY, "slow", slow)
    res = await execute_tool("slow", _state())
    assert res.status == ToolStatus.error
    assert "timed out" in res.message


async def test_execute_tool_nonresult_return_is_error(monkeypatch):
    from discharge_agent.tools import registry

    async def bad(state, **kwargs):
        return {"not": "a ToolResult"}

    monkeypatch.setitem(registry.TOOL_REGISTRY, "bad", bad)
    res = await execute_tool("bad", _state())
    assert res.status == ToolStatus.error
    assert "not ToolResult" in res.message


# =========================================================================== (b) medication reconciliation
async def test_reconcile_meds_flags_stopped_insulin():
    """Insulin present on admission, absent at discharge, no reason -> flagged high-risk change."""
    ev_adm = _ev("p45", 45, 3, "Inj. Lantus s/c HS")
    state = _state()
    # admission list is provided via scratch (the loop populates this)
    state.scratch["admission_medications"] = [
        _med("Lantus", route="s/c", phase="admission", reason=False, ev=ev_adm),
        _med("Emeset", phase="admission", reason=False, ev=_ev("p45", 45, 4, "Inj. Emeset")),
    ]
    # discharge meds: insulin dropped, antiemetic continued
    state.draft.discharge_medications = [
        _med("Emeset", phase="discharge", reason=False, ev=_ev("p2", 2, 5, "Tab Emeset")),
    ]

    res = await execute_tool("reconcile_medications", state)
    assert res.status in (ToolStatus.ok, ToolStatus.conflict)

    stopped = [c for c in res.data if c.change_type == "stopped"]
    assert len(stopped) == 1
    insulin_change = stopped[0]
    assert "insulin" in insulin_change.drug.lower() or "lantus" in insulin_change.drug.lower()
    assert insulin_change.flagged is True
    assert insulin_change.reason_documented is False

    # a high-severity safety flag was raised for the dropped high-risk drug
    safety = [f for f in state.flags if f.severity == "high" and f.category == "safety"]
    assert safety, "expected a high-severity safety flag for the stopped insulin"
    assert any("insulin" in f.message.lower() or "lantus" in f.message.lower() for f in safety)
    # the change is recorded on the draft too
    assert any(c.change_type == "stopped" for c in state.draft.medication_changes)


async def test_reconcile_meds_continued_not_flagged():
    """Same drug, same attributes, on both lists -> continued, not flagged."""
    state = _state()
    state.scratch["admission_medications"] = [_med("Emeset", phase="admission")]
    state.draft.discharge_medications = [_med("Emeset", phase="discharge")]
    res = await execute_tool("reconcile_medications", state)
    cont = [c for c in res.data if c.change_type == "continued"]
    assert len(cont) == 1
    assert cont[0].flagged is False


async def test_reconcile_meds_detects_dose_change():
    """Same drug, different dose, no reason -> 'changed' with the specific delta, flagged."""
    state = _state()
    state.scratch["admission_medications"] = [_med("Pantop", dose="40mg", phase="admission")]
    state.draft.discharge_medications = [_med("Pantop", dose="20mg", phase="discharge")]
    res = await execute_tool("reconcile_medications", state)
    changed = [c for c in res.data if c.change_type == "changed"]
    assert len(changed) == 1
    assert "40mg" in changed[0].detail and "20mg" in changed[0].detail
    assert changed[0].flagged is True


# =========================================================================== (c) drug interaction lookup
async def test_drug_interaction_lookup_finds_interaction():
    res = await execute_tool("drug_interaction_lookup", _state(), drugs=["ondansetron", "tramadol"])
    assert res.status == ToolStatus.ok
    assert res.data, "expected at least one interaction"
    pairs = {i["pair"] for i in res.data}
    assert "ondansetron|tramadol" in pairs
    assert res.meta.get("max_severity") == "major"


async def test_drug_interaction_lookup_brand_names_normalized():
    """Brand names (Emeset) normalize to ingredients before lookup."""
    res = await execute_tool("drug_interaction_lookup", _state(), drugs=["Emeset", "tramadol"])
    assert res.status == ToolStatus.ok
    assert any(i["pair"] == "ondansetron|tramadol" for i in res.data)


async def test_drug_interaction_lookup_none_is_empty():
    res = await execute_tool("drug_interaction_lookup", _state(), drugs=["paracetamol"])
    assert res.status == ToolStatus.empty  # <2 mappable drugs


# =========================================================================== (d) date reconciliation
async def test_reconcile_dates_flags_ambiguous():
    """'2/6/26' is ambiguous (2 Jun vs 6 Feb) -> pending/ambiguous, never committed."""
    state = _state()
    ev = _ev("p16", 16, 2, "Date of admission: 2/6/26")
    state.draft.admission_date = ClinicalValue.sourced_("admission_date", "2/6/26", [ev])
    res = await execute_tool("reconcile_dates", state)
    assert res.status == ToolStatus.conflict
    assert any(f.category == "ambiguous_date" for f in state.flags)
    # the date value is downgraded — not silently parsed into one reading
    assert state.draft.admission_date.status.value in ("pending", "conflicting")
    assert state.draft.admission_date.review_flag in ("ambiguous_date", "conflict")


async def test_reconcile_dates_unambiguous_passes():
    """'28/2/26' has only one valid reading (28 can't be a month) -> no ambiguity flag."""
    state = _state()
    ev = _ev("p45", 45, 1, "DOA 28/2/26")
    state.draft.admission_date = ClinicalValue.sourced_("admission_date", "28/2/26", [ev])
    res = await execute_tool("reconcile_dates", state)
    # no ambiguous-date flag for this field (may still be ok overall)
    amb = [f for f in state.flags if f.category == "ambiguous_date" and f.field == "admission_date"]
    assert not amb


async def test_reconcile_dates_conflicting_admission_dates():
    """Different admission dates across the record -> conflicting, both kept."""
    pages = [
        _page("p16", 16, ["Date of admission: 2/6/26"]),
        _page("p45", 45, ["Admission 28/2/26"]),
    ]
    state = _state(pages)
    ev = _ev("p16", 16, 1, "Date of admission: 2/6/26")
    state.draft.admission_date = ClinicalValue.sourced_("admission_date", "2/6/26", [ev])
    res = await execute_tool("reconcile_dates", state)
    assert res.status == ToolStatus.conflict
    assert any(f.category == "conflict" and f.field == "admission_date" for f in state.flags)


# =========================================================================== read_document
async def test_read_document_returns_pages():
    pages = [_page("p1", 1, ["Diagnosis: UTI", "RBS 496"]), _page("p2", 2, ["Follow up in 1 week"])]
    res = await execute_tool("read_document", _state(pages), pages=[1])
    assert res.status == ToolStatus.ok
    assert "Diagnosis: UTI" in res.data
    assert "Follow up" not in res.data  # page 2 was not requested
    assert res.evidence and res.evidence[0].page == 1


async def test_read_document_empty_when_no_match():
    pages = [_page("p1", 1, ["something"])]
    res = await execute_tool("read_document", _state(pages), pages=[99])
    assert res.status == ToolStatus.empty


async def test_read_document_error_without_provenance():
    state = RunState(patient_id="x", provenance=None)
    res = await execute_tool("read_document", state)
    assert res.status == ToolStatus.error


# =========================================================================== extract_section (mocked LLM)
async def test_extract_section_attaches_verified_evidence(monkeypatch):
    """A value whose quote verifies -> sourced with evidence; absent fields -> missing."""
    from discharge_agent.tools import extract as extract_mod

    pages = [_page("p1", 1, ["Patient is a known case of hypothyroidism", "She presented with fever"])]
    state = _state(pages)

    async def fake_structured(prompt, schema, **kwargs):
        # demographics: only sex present (quote verifies via the 'She' line), rest absent
        return schema.model_validate({
            "name": {"present": False, "evidence": []},
            "age": {"present": False, "evidence": []},
            "sex": {"value": "female", "present": True,
                    "evidence": [{"doc_id": "p1", "page": 1, "line_start": 2, "line_end": 2,
                                  "quote": "She presented with fever"}]},
            "mrn": {"present": False, "evidence": []},
            "weight": {"present": False, "evidence": []},
        })

    monkeypatch.setattr(extract_mod, "call_structured", fake_structured)
    res = await execute_tool("extract_section", state, section="demographics")
    assert res.status == ToolStatus.ok
    demo = res.data
    assert demo.sex.status.value == "sourced"
    assert demo.sex.value == "female"
    assert demo.sex.evidence[0].page == 1
    assert demo.name.status.value == "missing"
    assert demo.mrn.status.value == "missing"


async def test_extract_section_unverifiable_quote_downgraded(monkeypatch):
    """A claimed value whose quote is NOT in the source must not be asserted as sourced."""
    from discharge_agent.tools import extract as extract_mod

    pages = [_page("p1", 1, ["She presented with fever"])]
    state = _state(pages)

    async def fake_structured(prompt, schema, **kwargs):
        return schema.model_validate({
            "name": {"value": "John Doe", "present": True,
                     "evidence": [{"doc_id": "p1", "page": 1, "line_start": 1, "line_end": 1,
                                   "quote": "Name: John Doe"}]},  # this quote is NOT in the source
            "age": {"present": False}, "sex": {"present": False},
            "mrn": {"present": False}, "weight": {"present": False},
        })

    monkeypatch.setattr(extract_mod, "call_structured", fake_structured)
    res = await execute_tool("extract_section", state, section="demographics")
    # name was hallucinated (quote not in source) -> pending (unverified), never sourced
    assert res.data.name.status.value == "pending"
    assert res.data.name.review_flag == "unverified"


async def test_extract_section_unknown_section_is_error():
    res = await execute_tool("extract_section", _state([_page("p1", 1, ["x"])]), section="bogus")
    assert res.status == ToolStatus.error


async def test_extract_section_llm_failure_is_error(monkeypatch):
    """An LLMError inside extraction is reported, never crashes."""
    from discharge_agent.llm import LLMError
    from discharge_agent.tools import extract as extract_mod

    async def boom(prompt, schema, **kwargs):
        raise LLMError("no api key")

    monkeypatch.setattr(extract_mod, "call_structured", boom)
    res = await execute_tool("extract_section", _state([_page("p1", 1, ["x"])]), section="allergies")
    assert res.status == ToolStatus.error


async def test_extract_section_medications_shape(monkeypatch):
    """Medications come back as {'admission':[...], 'discharge':[...]} with ingredients mapped."""
    from discharge_agent.tools import extract as extract_mod

    pages = [_page("p2", 2, ["Discharge meds:", "Tab Pantop 40mg OD", "Inj Lantus s/c"])]
    state = _state(pages)

    async def fake_structured(prompt, schema, **kwargs):
        return schema.model_validate({
            "admission": [{"name": {"value": "Lantus", "present": True,
                                    "evidence": [{"doc_id": "p2", "page": 2, "line_start": 3,
                                                  "line_end": 3, "quote": "Inj Lantus s/c"}]},
                           "route": {"value": "s/c", "present": True,
                                     "evidence": [{"doc_id": "p2", "page": 2, "line_start": 3,
                                                   "line_end": 3, "quote": "Inj Lantus s/c"}]}}],
            "discharge": [{"name": {"value": "Pantop", "present": True,
                                    "evidence": [{"doc_id": "p2", "page": 2, "line_start": 2,
                                                  "line_end": 2, "quote": "Tab Pantop 40mg OD"}]},
                           "dose": {"value": "40mg", "present": True,
                                    "evidence": [{"doc_id": "p2", "page": 2, "line_start": 2,
                                                  "line_end": 2, "quote": "Tab Pantop 40mg OD"}]}}],
        })

    monkeypatch.setattr(extract_mod, "call_structured", fake_structured)
    res = await execute_tool("extract_section", state, section="medications")
    assert res.status == ToolStatus.ok
    assert set(res.data) == {"admission", "discharge"}
    adm, dis = res.data["admission"], res.data["discharge"]
    assert adm[0].rxnorm_ingredient == "insulin glargine"
    assert adm[0].source_phase == "admission"
    assert dis[0].rxnorm_ingredient == "pantoprazole"
    assert dis[0].dose.value == "40mg"


async def test_extract_section_allergies_preserved_verbatim(monkeypatch):
    """'not known' must survive as-is, never normalized to NKDA."""
    from discharge_agent.tools import extract as extract_mod

    pages = [_page("p16", 16, ["Allergies: not known"])]
    state = _state(pages)

    async def fake_structured(prompt, schema, **kwargs):
        return schema.model_validate({"items": [
            {"value": "not known", "present": True,
             "evidence": [{"doc_id": "p16", "page": 16, "line_start": 1, "line_end": 1,
                           "quote": "Allergies: not known"}]}]})

    monkeypatch.setattr(extract_mod, "call_structured", fake_structured)
    res = await execute_tool("extract_section", state, section="allergies")
    assert res.status == ToolStatus.ok
    assert res.data[0].value == "not known"


# =========================================================================== reconcile_pending (mocked LLM)
async def test_reconcile_pending_flags_resolved(monkeypatch):
    """Urine culture 'awaited' (p.1) but a result exists (p.43) -> flagged, both sources."""
    # NOTE: tools/__init__ re-exports a `reconcile_pending` *function*, which shadows the
    # submodule attribute on the package; reach the module object via sys.modules.
    import sys
    rp_mod = sys.modules["discharge_agent.tools.reconcile_pending"]

    pages = [
        _page("p1", 1, ["Urine culture: report awaited"]),
        _page("p43", 43, ["URINE CULTURE & SENSITIVITY", "NO SIGNIFICANT BACTERIURIA"]),
    ]
    state = _state(pages)
    state.draft.pending_results = [ClinicalValue.sourced_(
        "pending_result", "urine culture report awaited",
        [_ev("p1", 1, 1, "Urine culture: report awaited")])]

    async def fake_structured(prompt, schema, **kwargs):
        return schema.model_validate({
            "resolved": True, "result_value": "NO SIGNIFICANT BACTERIURIA",
            "doc_id": "p43", "page": 43, "line_start": 2, "line_end": 2,
            "quote": "NO SIGNIFICANT BACTERIURIA"})

    monkeypatch.setattr(rp_mod, "call_structured", fake_structured)
    res = await execute_tool("reconcile_pending", state)
    assert res.status == ToolStatus.conflict
    pend = [f for f in state.flags if f.category == "pending"]
    assert pend
    assert "43" in pend[0].message
    # both the pending and resolved evidence are attached
    assert any(e.page == 1 for e in pend[0].evidence) and any(e.page == 43 for e in pend[0].evidence)


async def test_reconcile_pending_unverifiable_resolution_ignored(monkeypatch):
    """If the resolved quote can't be verified in the record, do NOT assert resolution."""
    import sys
    rp_mod = sys.modules["discharge_agent.tools.reconcile_pending"]

    pages = [_page("p1", 1, ["Urine culture: report awaited"])]
    state = _state(pages)
    state.draft.pending_results = [ClinicalValue.sourced_(
        "pending_result", "urine culture", [_ev("p1", 1, 1, "Urine culture: report awaited")])]

    async def fake_structured(prompt, schema, **kwargs):
        return schema.model_validate({
            "resolved": True, "result_value": "negative", "doc_id": "p99", "page": 99,
            "line_start": 1, "line_end": 1, "quote": "this quote does not exist anywhere"})

    monkeypatch.setattr(rp_mod, "call_structured", fake_structured)
    res = await execute_tool("reconcile_pending", state)
    assert res.status == ToolStatus.ok  # nothing verifiably resolved
    assert not [f for f in state.flags if f.category == "pending"]


async def test_reconcile_pending_empty_without_pending():
    res = await execute_tool("reconcile_pending", _state([_page("p1", 1, ["x"])]))
    assert res.status == ToolStatus.empty


# =========================================================================== reconcile_diagnoses (mocked LLM)
async def test_reconcile_diagnoses_severity_and_omission(monkeypatch):
    """Source says pyelonephritis + diabetes; draft says UTI only -> severity conflict + omission."""
    from discharge_agent.tools import reconcile_dx as dx_mod

    pages = [
        _page("p41", 41, ["CT KUB: features of acute pyelonephritis"]),
        _page("p49", 49, ["Impression: uncontrolled T2DM"]),
    ]
    state = _state(pages)
    state.draft.principal_diagnoses = [ClinicalValue.sourced_(
        "principal_diagnosis", "UTI", [_ev("p1", 1, 1, "Diagnosis: UTI")])]

    async def fake_structured(prompt, schema, **kwargs):
        return schema.model_validate({"diagnoses": [
            {"name": "acute pyelonephritis", "severity": "acute", "doc_id": "p41", "page": 41,
             "line_start": 1, "line_end": 1, "quote": "CT KUB: features of acute pyelonephritis"},
            {"name": "uncontrolled T2DM", "severity": "uncontrolled", "doc_id": "p49", "page": 49,
             "line_start": 1, "line_end": 1, "quote": "Impression: uncontrolled T2DM"},
        ]})

    monkeypatch.setattr(dx_mod, "call_structured", fake_structured)
    res = await execute_tool("reconcile_diagnoses", state)
    assert res.status == ToolStatus.conflict
    # pyelonephritis vs UTI -> severity/kind conflict
    assert any(c.kind == "diagnosis_severity" for c in state.conflicts)
    assert any(f.category == "conflict" for f in state.flags)
    # diabetes -> omission (unrelated to UTI)
    omissions = [f for f in state.flags if f.category == "omission"]
    assert omissions
    assert any("t2dm" in f.message.lower() or "diabetes" in f.message.lower() for f in omissions)


# =========================================================================== escalate_flag
async def test_escalate_flag_appends_flag():
    state = _state()
    res = await execute_tool("escalate_flag", state, message="Na 127 — severe hyponatremia",
                             severity="critical", category="safety", field="sodium")
    assert res.status == ToolStatus.ok
    assert len(state.flags) == 1
    assert state.flags[0].severity == "critical"
    assert state.flags[0].category == "safety"
    assert "hyponatremia" in state.flags[0].message
