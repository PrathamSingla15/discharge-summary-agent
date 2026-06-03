"""Output renderers: the four Part-1 deliverables (design §5.8).

  * ``render_json``     -> discharge_summary.json  (the structured draft, lossless)
  * ``render_markdown`` -> discharge_summary.md    (human-readable; status badge +
                                                    confidence + source doc/page per value)
  * ``render_flags``    -> flags.md                (the do-not-bury surface: every
                                                    conflict / missing / pending / safety item)

``trace.jsonl`` is written by the loop's TraceWriter, not here.

The renderers are pure (state -> str); ``write_outputs`` is the only side effect.
Every value is shown with a status badge so a reviewer can see at a glance what is
sourced vs missing/pending/conflicting — the no-fabrication guarantee made visible.
"""
from __future__ import annotations

import logging
from pathlib import Path

from discharge_agent.schemas import (
    ClinicalValue,
    Conflict,
    Demographics,
    DischargeSummaryDraft,
    Evidence,
    FieldStatus,
    Flag,
    MedicationEntry,
    RunState,
)

logger = logging.getLogger("discharge_agent.output")

_BADGE = {
    FieldStatus.sourced: "[SOURCED]",
    FieldStatus.missing: "[MISSING]",
    FieldStatus.pending: "[PENDING]",
    FieldStatus.conflicting: "[CONFLICT]",
}
_SEVERITY_ORDER = {"critical": 0, "high": 1, "moderate": 2, "low": 3, "info": 4}


# --------------------------------------------------------------------------- JSON
def render_json(state: RunState) -> str:
    """The structured draft as pretty JSON (lossless; every value keeps status+evidence)."""
    return state.draft.model_dump_json(indent=2)


# --------------------------------------------------------------------------- helpers
def _cite(evidence: list[Evidence]) -> str:
    """Render evidence as a compact `doc p.N` source list (deduplicated)."""
    seen: list[str] = []
    for e in evidence:
        ref = f"{e.doc_id or '?'} p.{e.page}" if e.page else (e.doc_id or "?")
        if ref not in seen:
            seen.append(ref)
    return ", ".join(seen)


def _conf(cv: ClinicalValue) -> str:
    return f" (conf {cv.confidence:.2f})" if cv.confidence is not None else ""


def _badge(cv: ClinicalValue) -> str:
    return _BADGE.get(cv.status, "[?]")


def _fmt_value(cv: ClinicalValue) -> str:
    """One-line rendering of a ClinicalValue: badge + value + confidence + source/flag."""
    badge = _badge(cv)
    if cv.status == FieldStatus.conflicting:
        alts = cv.conflict or []
        parts = []
        for a in alts:
            src = _cite(a.evidence)
            parts.append(f"“{a.value}”" + (f" ({src})" if src else ""))
        body = "  vs  ".join(parts) if parts else "(conflicting values)"
        return f"{badge} {body}"
    value = cv.value if cv.value not in (None, "") else "_(not documented)_"
    src = _cite(cv.evidence)
    tail = f" — source: {src}" if src else ""
    flag = f" [flag: {cv.review_flag}]" if cv.review_flag and cv.status != FieldStatus.sourced else ""
    return f"{badge} {value}{_conf(cv)}{tail}{flag}"


def _fmt_list(values: list[ClinicalValue], empty: str) -> list[str]:
    if not values:
        return [f"- _{empty}_"]
    return [f"- {_fmt_value(cv)}" for cv in values]


def _fmt_demographics(d: Demographics) -> list[str]:
    rows = [("Name", d.name), ("Age", d.age), ("Sex", d.sex), ("MRN", d.mrn), ("Weight", d.weight)]
    return [f"- **{label}:** {_fmt_value(cv)}" for label, cv in rows]


def _fmt_med(m: MedicationEntry) -> str:
    """One markdown table row for a discharge medication."""
    def cell(cv: ClinicalValue) -> str:
        if cv.value not in (None, ""):
            return cv.value.replace("|", "\\|")
        return "_missing_" if cv.status == FieldStatus.missing else "_?_"

    name = cell(m.name)
    reason = "yes" if m.reason_documented else "no"
    return (f"| {name} | {cell(m.dose)} | {cell(m.route)} | {cell(m.frequency)} "
            f"| {m.change_type} | {reason} |")


# --------------------------------------------------------------------------- Markdown
def render_markdown(state: RunState) -> str:
    """Human-readable draft: every section with status badges, confidence, and sources."""
    d = state.draft
    L: list[str] = []
    L.append(f"# Discharge Summary DRAFT — {d.patient_id or 'patient'}")
    L.append("")
    L.append("> **DRAFT for clinician review — not a finalized clinical document.** "
             "Every value carries a status badge: "
             "`[SOURCED]` (evidence-backed) · `[MISSING]` (not in any source) · "
             "`[PENDING]` (found but unverified/awaiting) · `[CONFLICT]` (sources disagree).")
    L.append("")

    # 1. Demographics
    L.append("## 1. Demographics")
    L.extend(_fmt_demographics(d.demographics))
    L.append("")

    # 2. Admission & discharge dates
    L.append("## 2. Admission & Discharge Dates")
    L.append(f"- **Admission date:** {_fmt_value(d.admission_date)}")
    L.append(f"- **Discharge date:** {_fmt_value(d.discharge_date)}")
    L.append("")

    # 3. Diagnoses
    L.append("## 3. Diagnoses")
    L.append("**Principal:**")
    L.extend(_fmt_list(d.principal_diagnoses, "none documented"))
    L.append("")
    L.append("**Secondary:**")
    L.extend(_fmt_list(d.secondary_diagnoses, "none documented"))
    L.append("")

    # 4. Hospital course
    L.append("## 4. Hospital Course")
    L.extend(_fmt_list(d.hospital_course, "no hospital course documented"))
    L.append("")

    # 5. Procedures
    L.append("## 5. Procedures")
    L.extend(_fmt_list(d.procedures, "no procedures documented"))
    L.append("")

    # 6. Discharge medications (+ changes)
    L.append("## 6. Discharge Medications")
    if d.discharge_medications:
        L.append("| Medication | Dose | Route | Frequency | Change | Reason documented |")
        L.append("|---|---|---|---|---|---|")
        L.extend(_fmt_med(m) for m in d.discharge_medications)
    else:
        L.append("- _no discharge medications documented_")
    L.append("")
    L.append("**Medication changes (admission → discharge):**")
    if d.medication_changes:
        for c in d.medication_changes:
            flag = "  ⚠ **UNEXPLAINED — flag for reconciliation**" if c.flagged else ""
            detail = f" — {c.detail}" if c.detail else ""
            src = _cite(c.evidence)
            tail = f" (source: {src})" if src else ""
            L.append(f"- **{c.drug}**: {c.change_type}{detail}{tail}{flag}")
    else:
        L.append("- _no reconciled changes recorded_")
    L.append("")

    # 7. Allergies
    L.append("## 7. Allergies")
    L.extend(_fmt_list(d.allergies, "no allergy information documented"))
    L.append("")

    # 8. Follow-up
    L.append("## 8. Follow-up Instructions")
    L.extend(_fmt_list(d.follow_up, "no follow-up documented"))
    L.append("")

    # 9. Pending results
    L.append("## 9. Pending Results")
    L.extend(_fmt_list(d.pending_results, "no pending results documented"))
    L.append("")

    # 10. Discharge condition
    L.append("## 10. Discharge Condition")
    L.append(f"- {_fmt_value(d.discharge_condition)}")
    L.append("")

    # Footer: pointer to flags + counts
    counts = _status_counts(state)
    L.append("---")
    L.append(f"**Field status counts:** sourced {counts['sourced']} · missing {counts['missing']} · "
             f"pending {counts['pending']} · conflicting {counts['conflicting']}.")
    L.append(f"**{len(d.flags)} clinician-review flag(s)** and **{len(d.conflicts)} recorded conflict(s)** "
             "— see `flags.md`.")
    if state.finish_reason:
        L.append(f"_Run finished: {state.finish_reason}._")
    return "\n".join(L)


# --------------------------------------------------------------------------- Flags
def render_flags(state: RunState) -> str:
    """The flags report: conflicts + every review flag, grouped by severity (do-not-bury).

    Reads ONLY the (deduped) draft.flags / draft.conflicts populated by
    assemble_summary — never state.* — so nothing double-lists.
    """
    flags = state.draft.flags
    conflicts = state.draft.conflicts
    L: list[str] = []
    L.append(f"# Clinician-Review Flags — {state.draft.patient_id or state.patient_id or 'patient'}")
    L.append("")
    L.append(f"Total: **{len(flags)} flag(s)**, **{len(conflicts)} recorded conflict(s)**. "
             "These items must be reviewed before finalizing the summary.")
    L.append("")

    if not flags:
        L.append("_No flags raised._")
    else:
        by_sev: dict[str, list[Flag]] = {}
        for f in flags:
            by_sev.setdefault(f.severity, []).append(f)
        for sev in sorted(by_sev, key=lambda s: _SEVERITY_ORDER.get(s, 99)):
            L.append(f"## {sev.upper()} ({len(by_sev[sev])})")
            for f in by_sev[sev]:
                src = _cite(f.evidence)
                tail = f" (source: {src})" if src else ""
                field = f" [{f.field}]" if f.field else ""
                L.append(f"- **{f.category}**{field}: {f.message}{tail}")
            L.append("")

    L.append("## Recorded Conflicts")
    if not conflicts:
        L.append("_No conflicts recorded._")
    else:
        for c in conflicts:
            L.append(f"### {c.field}" + (f" ({c.kind})" if c.kind else ""))
            for v in c.values:
                src = _cite(v.evidence)
                tail = f" — source: {src}" if src else ""
                L.append(f"- “{v.value}”{tail}")
            if c.note:
                L.append(f"  _Note: {c.note}_")
            L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- counts + write
def _status_counts(state: RunState) -> dict[str, int]:
    """Count every leaf ClinicalValue in the draft by status (for summaries)."""
    counts = {s.value: 0 for s in FieldStatus}
    d = state.draft

    def tally(cv: ClinicalValue) -> None:
        counts[cv.status.value] = counts.get(cv.status.value, 0) + 1

    dem = d.demographics
    for cv in (dem.name, dem.age, dem.sex, dem.mrn, dem.weight):
        tally(cv)
    for cv in (d.admission_date, d.discharge_date, d.discharge_condition):
        tally(cv)
    for lst in (d.principal_diagnoses, d.secondary_diagnoses, d.hospital_course,
                d.procedures, d.allergies, d.follow_up, d.pending_results):
        for cv in lst:
            tally(cv)
    for m in d.discharge_medications:
        for cv in (m.name, m.dose, m.route, m.frequency):
            tally(cv)
    return counts


def write_outputs(state: RunState, out_dir: str | Path) -> dict[str, Path]:
    """Write discharge_summary.json/.md and flags.md into ``out_dir``.

    Returns the map of written paths. ``trace.jsonl`` is owned by the loop's
    TraceWriter and is not (re)written here.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / "discharge_summary.json",
        "markdown": out / "discharge_summary.md",
        "flags": out / "flags.md",
    }
    paths["json"].write_text(render_json(state), encoding="utf-8")
    paths["markdown"].write_text(render_markdown(state), encoding="utf-8")
    paths["flags"].write_text(render_flags(state), encoding="utf-8")
    logger.info("[OUTPUT] wrote %s", ", ".join(str(p) for p in paths.values()))
    return paths
