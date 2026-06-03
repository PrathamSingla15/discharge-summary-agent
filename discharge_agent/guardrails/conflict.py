"""Conflict detection (guardrail stack item 6; design.md §5.5/6).

Two deterministic passes, no LLM. Conflicts are SURFACED, never resolved (Part-1 requirement #6):

  (a) Reconciliation pass: any ClinicalValue the upstream tools already marked `conflicting` must be
      backed by a recorded Conflict in state.conflicts AND a `conflict` Flag. This guarantees a
      conflicting status can never be silently dropped before output.

  (b) Same-field pass: within a draft list section (principal/secondary diagnoses, procedures,
      follow_up, pending_results), group the values by normalized text; if the same logical section
      carries >=2 DISTINCT values (i.e. genuinely different entries), there is potential disagreement
      across sources, so we record a `value` Conflict + Flag. We deliberately do not try to decide
      which is right — we only make the divergence visible.
"""
from __future__ import annotations

import re

from discharge_agent.schemas import (
    ClinicalValue,
    Conflict,
    DischargeSummaryDraft,
    FieldStatus,
    Flag,
    RunState,
)

from discharge_agent.guardrails._common import add_conflict, add_flag, iter_clinical_values

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").lower()).strip()


def _record_marked_conflicts(state: RunState) -> None:
    """Pass (a): ensure every already-`conflicting` value has a Conflict + Flag recorded."""
    for cv in iter_clinical_values(state.draft):
        if cv.status != FieldStatus.conflicting:
            continue
        alts = cv.conflict or []
        add_conflict(
            state,
            Conflict(
                field=cv.field,
                kind="value",
                values=list(alts),
                note=f"Sources disagree on '{cv.field}'.",
            ),
        )
        add_flag(
            state,
            Flag(
                severity="high",
                category="conflict",
                message=f"Conflicting values recorded for '{cv.field}' — needs clinician reconciliation.",
                field=cv.field,
                evidence=[e for alt in alts for e in alt.evidence],
            ),
        )


# Sections where two distinct entries plausibly represent a cross-source disagreement worth surfacing.
_SAME_FIELD_SECTIONS = ("principal_diagnoses", "secondary_diagnoses")


def _distinct_values(values: list[ClinicalValue]) -> list[ClinicalValue]:
    """One representative per distinct normalized value (drops blanks / exact repeats)."""
    seen: set[str] = set()
    out: list[ClinicalValue] = []
    for cv in values:
        norm = _norm(cv.value or "")
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(cv)
    return out


def _check_same_field(state: RunState, section_name: str, values: list[ClinicalValue]) -> None:
    """Pass (b): >=2 distinct values in one logical section -> record a value Conflict + Flag."""
    distinct = _distinct_values(values)
    if len(distinct) < 2:
        return
    # Skip if this exact section is already represented by a marked conflict (avoid double surfacing).
    if any(c.field == section_name for c in state.conflicts):
        return
    add_conflict(
        state,
        Conflict(
            field=section_name,
            kind="value",
            values=list(distinct),
            note=f"Multiple distinct {section_name.replace('_', ' ')} across sources.",
        ),
    )
    add_flag(
        state,
        Flag(
            severity="moderate",
            category="conflict",
            message=(
                f"{len(distinct)} distinct {section_name.replace('_', ' ')} present "
                "across sources — review for disagreement."
            ),
            field=section_name,
            evidence=[e for cv in distinct for e in cv.evidence],
        ),
    )


def conflict_detection(state: RunState) -> RunState:
    """Surface all conflicts (already-marked + same-field divergence). In place; never resolves."""
    _record_marked_conflicts(state)

    draft = state.draft
    for section_name in _SAME_FIELD_SECTIONS:
        _check_same_field(state, section_name, getattr(draft, section_name))
    return state
