"""Critical-value detector (guardrail stack item 7; design.md §5.5/7).

Rule-based, deterministic safety net that makes dangerous findings impossible to bury. Three jobs:

  1. Lab/vital thresholds — scan the draft values AND the raw provenance text for recognizable
     analyte/value pairs (sodium, potassium, glucose/RBS, creatinine, CRP, hemoglobin, systolic BP),
     classify each via knowledge.classify_value, and raise:
       - severity="critical" for a `critical` level (e.g. RBS 496, Na 124),
       - severity="high" for a notable `abnormal` electrolyte or glucose (e.g. Na 127, K 2.9).
  2. Drug interactions — run knowledge.check_interactions over the current discharge med ingredients
     and raise an `interaction` flag per hit (severity scaled by the DDI severity).
  3. Unexplained high-risk stop — any medication_change that STOPS a high-risk-class drug
     (insulin, anticoagulant, antibiotic, ...) with no documented reason -> a `safety` flag. This is
     the "insulin dropped despite RBS 496" case.

These flags are the mandatory escalations: surfaced for the clinician, never silently accepted.
"""
from __future__ import annotations

import re
from typing import Iterable

from discharge_agent.knowledge import (
    check_interactions,
    classify_value,
    find_analyte,
    high_risk_classes,
    load_thresholds,
    normalize_drug,
)
from discharge_agent.schemas import Evidence, Flag, RunState

from discharge_agent.guardrails._common import add_flag, iter_clinical_values

# Map a severity label to a Flag severity for DDI hits.
_DDI_SEVERITY = {"major": "high", "moderate": "moderate", "minor": "low"}


def _analyte_pattern() -> re.Pattern:
    """Build one regex matching '<analyte alias> <sep> <number>' for every known analyte/alias.

    Aliases are sorted longest-first so e.g. 'serum sodium' is preferred over a bare 's'. The alias
    is bounded by non-letter lookarounds; an optional ionic charge ('+') and a flexible separator
    (':', '-', '=', whitespace, or 'of'/'is') may sit between the alias and the number.
    """
    th = load_thresholds()["analytes"]
    names: list[str] = []
    for key, spec in th.items():
        names.append(key)
        names.extend(spec.get("aliases", []))
    # longest first; escape regex metachars (e.g. 'k+').
    alts = sorted({n for n in names}, key=len, reverse=True)
    alts_re = "|".join(re.escape(a) for a in alts)
    # name -> optional ionic charge (na+/k+) -> optional separator (':','-','=','of','is') -> number.
    # A trailing `(?![A-Za-z])` (instead of `\b`) avoids the word-boundary trap when an alias itself
    # ends in '+' (e.g. 'k+'), while still rejecting partial-word hits like 'kphone'.
    return re.compile(
        rf"(?<![A-Za-z])(?P<name>{alts_re})(?![A-Za-z])\s*\+?\s*(?:[:=\-]|of|is)?\s*"
        rf"(?P<value>-?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )


_ANALYTE_RE = _analyte_pattern()

# Blood pressure written as systolic/diastolic (e.g. "BP 88/60"). We extract the SYSTOLIC (first
# number) and classify it as systolic_bp so documented hypotension is caught even when not labelled
# 'SBP'. The trailing '/<num>' is what distinguishes a BP reading from a bare systolic value.
_BP_RE = re.compile(
    r"(?<![A-Za-z])(?:bp|b\.p\.?|blood\s*pressure)(?![A-Za-z])\s*(?:[:=\-]|of|is)?\s*"
    r"(?P<sys>\d{2,3})\s*/\s*\d{2,3}",
    re.IGNORECASE,
)


def _extract_pairs(text: str) -> list[tuple[str, str]]:
    """Pull (analyte_alias, value) pairs from free text via the analyte + blood-pressure regexes."""
    out: list[tuple[str, str]] = []
    blob = text or ""
    for m in _ANALYTE_RE.finditer(blob):
        out.append((m.group("name"), m.group("value")))
    for m in _BP_RE.finditer(blob):
        out.append(("systolic_bp", m.group("sys")))
    return out


def _scan_lab_values(state: RunState) -> None:
    """Classify analyte/value pairs from the draft + provenance and flag critical/notable-abnormal."""
    # Gather candidate text: every draft value, plus the full provenance text (catch buried labs).
    texts: list[str] = [cv.value for cv in iter_clinical_values(state.draft) if cv.value]
    if state.provenance is not None:
        texts.append(state.provenance.all_text())

    # De-dupe on (canonical analyte, numeric value) so the same lab on many pages flags once.
    seen: set[tuple[str, float]] = set()
    for blob in texts:
        for alias, raw in _extract_pairs(blob):
            res = classify_value(alias, raw)
            if res["level"] not in ("critical", "abnormal"):
                continue
            canon = res.get("analyte", alias)
            num = res.get("value")
            key = (canon, float(num)) if num is not None else (canon, raw)
            if key in seen:
                continue
            seen.add(key)

            is_electro_or_glucose = canon in ("sodium", "potassium", "glucose")
            if res["level"] == "critical":
                severity = "critical"
            elif is_electro_or_glucose:
                severity = "high"
            else:
                # abnormal but not a flagged electrolyte/glucose -> skip (avoid alert fatigue)
                continue

            add_flag(
                state,
                Flag(
                    severity=severity,
                    category="safety",
                    message=f"Critical/abnormal value: {res['message'] or f'{canon} {raw}'}.",
                    field=canon,
                ),
            )


def _med_ingredients(state: RunState) -> list[str]:
    """Resolve discharge-med names -> ingredient strings (for DDI checking)."""
    ings: list[str] = []
    for med in state.draft.discharge_medications:
        ing = med.rxnorm_ingredient
        if not ing and med.name.value:
            ing = normalize_drug(med.name.value).get("ingredient")
        if ing:
            ings.append(ing)
    return ings


def _scan_interactions(state: RunState) -> None:
    """Flag every drug-drug interaction among the current discharge-med ingredients."""
    ings = _med_ingredients(state)
    if len(ings) < 2:
        return
    for hit in check_interactions(ings):
        sev = _DDI_SEVERITY.get(hit.get("severity", "moderate"), "moderate")
        add_flag(
            state,
            Flag(
                severity=sev,
                category="interaction",
                message=(
                    f"Potential drug interaction ({hit.get('severity', 'moderate')}): "
                    f"{hit['pair'].replace('|', ' + ')} — {hit.get('description', '')}".strip()
                ),
                field="discharge_medications",
            ),
        )


def _scan_unexplained_stops(state: RunState) -> None:
    """Flag any unexplained STOP of a high-risk-class drug (e.g. insulin dropped, RBS 496)."""
    risky = high_risk_classes()
    for change in state.draft.medication_changes:
        if change.change_type != "stopped" or change.reason_documented:
            continue
        info = normalize_drug(change.drug)
        drug_class = (info.get("drug_class") or "").lower()
        if drug_class and drug_class in {c.lower() for c in risky}:
            add_flag(
                state,
                Flag(
                    severity="high",
                    category="safety",
                    message=(
                        f"High-risk medication stopped without documented reason: "
                        f"{change.drug} ({drug_class}). {change.detail}".strip()
                    ),
                    field="medication_changes",
                    evidence=list(change.evidence),
                ),
            )


def critical_value_detector(state: RunState) -> RunState:
    """Run all three safety scans and append escalation flags. In place; deterministic, no LLM."""
    _scan_lab_values(state)
    _scan_interactions(state)
    _scan_unexplained_stops(state)
    return state
