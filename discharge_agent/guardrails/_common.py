"""Shared helpers for the guardrail stack.

Two responsibilities:
  1. `iter_clinical_values(draft)` — the single traversal that visits EVERY ClinicalValue in the
     draft (demographics leaves, the two date fields, discharge_condition, every list section, and
     each MedicationEntry's name/dose/route/frequency/duration). Guardrails iterate this so none of
     them can silently miss a field.
  2. `add_flag` / `add_conflict` — record a Flag/Conflict on the RunState, de-duplicated. These write
     ONLY to `state.flags` / `state.conflicts` — the single source of truth (the tools write there
     too, so `state.*` is the complete union). The loop's `assemble_summary` copies `state.* ->
     draft.*` once at finalize and the renderer reads `draft.*` only; writing to a single list keeps
     findings from being duplicated.
"""
from __future__ import annotations

from typing import Iterator

from discharge_agent.schemas import (
    ClinicalValue,
    Conflict,
    DischargeSummaryDraft,
    Flag,
    MedicationEntry,
    RunState,
)


def iter_clinical_values(draft: DischargeSummaryDraft) -> Iterator[ClinicalValue]:
    """Yield every ClinicalValue contained in the draft, including the nested ones.

    Order: demographics -> dates -> diagnoses -> hospital_course -> procedures ->
    medication sub-fields -> allergies -> follow_up -> pending_results -> discharge_condition.
    A guardrail that loops over this is guaranteed to see the whole draft.
    """
    demo = draft.demographics
    for leaf in (demo.name, demo.age, demo.sex, demo.mrn, demo.weight):
        yield leaf

    yield draft.admission_date
    yield draft.discharge_date

    for section in (
        draft.principal_diagnoses,
        draft.secondary_diagnoses,
        draft.hospital_course,
        draft.procedures,
    ):
        yield from section

    for med in draft.discharge_medications:
        yield from _iter_med_values(med)

    for section in (draft.allergies, draft.follow_up, draft.pending_results):
        yield from section

    yield draft.discharge_condition


def _iter_med_values(med: MedicationEntry) -> Iterator[ClinicalValue]:
    yield med.name
    yield med.dose
    yield med.route
    yield med.frequency
    yield med.duration


def _flag_key(f: Flag) -> tuple:
    return (f.severity, f.category, f.field, f.message)


def add_flag(state: RunState, flag: Flag) -> None:
    """Append `flag` to `state.flags` (the single source of truth), skipping an exact duplicate."""
    key = _flag_key(flag)
    if not any(_flag_key(existing) == key for existing in state.flags):
        state.flags.append(flag)


def _conflict_key(c: Conflict) -> tuple:
    return (c.field, c.kind, c.note)


def add_conflict(state: RunState, conflict: Conflict) -> None:
    """Append `conflict` to `state.conflicts` (the single source of truth), skipping a duplicate."""
    key = _conflict_key(conflict)
    if not any(_conflict_key(existing) == key for existing in state.conflicts):
        state.conflicts.append(conflict)
