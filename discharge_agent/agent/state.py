"""State helpers: write tool results into the draft, and finalize the draft.

The agent loop stays thin by delegating two responsibilities here:

  * ``apply_section`` — take the payload of an ``extract_section`` tool call and
    write it into the right field(s) of ``state.draft``. The payload shape is the
    fixed contract from the tools module (one shape per section). This is the only
    place that knows the section->field mapping, so the loop never special-cases
    individual sections.

  * ``assemble_summary`` — the FINALIZE step: stamp the patient id and lift the
    run-level ``conflicts``/``flags`` onto the draft so the rendered output is
    self-contained.

Reconciliation and drug-interaction tools mutate ``state`` directly (they append
flags / conflicts / medication_changes), so they are NOT handled here — only the
``extract_section`` payloads are mapped.
"""
from __future__ import annotations

import logging
from typing import Any

from discharge_agent.schemas import (
    ClinicalValue,
    Conflict,
    Demographics,
    DischargeSummaryDraft,
    Flag,
    MedicationEntry,
    RunState,
)

logger = logging.getLogger("discharge_agent.agent")

# The canonical 10 required output sections, in extraction order. The planner
# emits one extract_section step per entry; `apply_section` knows where each lands.
SECTIONS: tuple[str, ...] = (
    "demographics",
    "admission_date",
    "discharge_date",
    "diagnoses",
    "hospital_course",
    "procedures",
    "medications",
    "allergies",
    "follow_up",
    "pending_results",
    "discharge_condition",
)

# Sections whose payload is a single ClinicalValue written to a scalar draft field.
_SCALAR_FIELDS = {"admission_date", "discharge_date", "discharge_condition"}
# Sections whose payload is a list[ClinicalValue] written to a list draft field.
_LIST_FIELDS = {"hospital_course", "procedures", "allergies", "follow_up", "pending_results"}


def _as_clinical_value(field: str, data: Any) -> ClinicalValue:
    """Coerce a tool payload into a ClinicalValue (tolerant of dict payloads)."""
    if isinstance(data, ClinicalValue):
        return data
    if isinstance(data, dict):
        try:
            return ClinicalValue.model_validate(data)
        except Exception:  # malformed -> treat as missing rather than crash
            return ClinicalValue.missing_(field)
    if data is None:
        return ClinicalValue.missing_(field)
    # A bare string value with no provenance can only be recorded as pending
    # (sourced requires evidence) — never assert it as sourced.
    return ClinicalValue.pending_(field, value=str(data), flag="unverified")


def _as_clinical_list(field: str, data: Any) -> list[ClinicalValue]:
    """Coerce a tool payload into a list[ClinicalValue]."""
    if data is None:
        return []
    items = data if isinstance(data, (list, tuple)) else [data]
    return [_as_clinical_value(field, it) for it in items]


def _as_med_list(data: Any) -> list[MedicationEntry]:
    """Coerce a payload into a list[MedicationEntry] (skip anything malformed)."""
    out: list[MedicationEntry] = []
    for it in data or []:
        if isinstance(it, MedicationEntry):
            out.append(it)
        elif isinstance(it, dict):
            try:
                out.append(MedicationEntry.model_validate(it))
            except Exception:
                continue
    return out


def apply_section(state: RunState, section: str, data: Any) -> None:
    """Write an ``extract_section`` payload into ``state.draft``.

    Unknown sections are recorded in ``state.notes`` rather than dropped silently,
    so a planner/tool mismatch is observable instead of a swallowed result.
    """
    draft = state.draft

    if section == "demographics":
        if isinstance(data, Demographics):
            draft.demographics = data
        elif isinstance(data, dict):
            try:
                draft.demographics = Demographics.model_validate(data)
            except Exception:
                state.notes.append("demographics payload malformed; left as missing")
        return

    if section in _SCALAR_FIELDS:
        setattr(draft, section, _as_clinical_value(section, data))
        return

    if section in _LIST_FIELDS:
        setattr(draft, section, _as_clinical_list(section, data))
        return

    if section == "diagnoses":
        d = data or {}
        draft.principal_diagnoses = _as_clinical_list("principal_diagnosis", d.get("principal"))
        draft.secondary_diagnoses = _as_clinical_list("secondary_diagnosis", d.get("secondary"))
        return

    if section == "medications":
        d = data or {}
        # Discharge meds are the rendered list; admission meds are stashed in
        # scratch for the reconciliation tool to diff against.
        draft.discharge_medications = _as_med_list(d.get("discharge"))
        state.scratch["admission_medications"] = d.get("admission") or []
        return

    state.notes.append(f"apply_section: unknown section '{section}' (payload ignored)")
    logger.warning("[STATE] unknown section '%s' — payload not applied", section)


def _dedupe_flags(flags: list[Flag]) -> list[Flag]:
    """Drop duplicate flags, keyed on (category, message, field), preserving order.

    Tools and guardrails both write to the single state.flags list, so the same
    concern can be raised twice (e.g. a missing field flagged at extract time and
    again by a sweep). We collapse exact repeats so the flags surface reads cleanly.
    """
    seen: set[tuple[str, str, str]] = set()
    out: list[Flag] = []
    for f in flags:
        key = (f.category, f.message, f.field)
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def _dedupe_conflicts(conflicts: list[Conflict]) -> list[Conflict]:
    """Drop duplicate conflicts, keyed on (field, kind), preserving order."""
    seen: set[tuple[str, str]] = set()
    out: list[Conflict] = []
    for c in conflicts:
        key = (c.field, c.kind)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def assemble_summary(state: RunState) -> DischargeSummaryDraft:
    """FINALIZE: stamp identity and surface run-level conflicts/flags on the draft.

    ``state.flags`` / ``state.conflicts`` are the SINGLE source of truth — both tools
    and guardrails append there. Here we lift them onto the draft (deduped) so the
    draft is the only thing the renderers ever read. Idempotent: re-running replaces
    rather than appends, so repeated calls do not duplicate entries.
    """
    draft = state.draft
    if not draft.patient_id:
        draft.patient_id = state.patient_id
    draft.conflicts = _dedupe_conflicts(state.conflicts)
    draft.flags = _dedupe_flags(state.flags)
    return draft
