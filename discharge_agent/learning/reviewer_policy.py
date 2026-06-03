"""reviewer_policy.py — frozen hidden rubric for "Dr. Aster", the simulated reviewer.

NEVER imported by the learner (reviewer.py/reviewer_policy.py are hidden from the loop).
The learner receives only (draft, doctor_final) JSON.

Version is stamped so every (draft, edited) pair is traceable.
"""
from __future__ import annotations

import copy
from typing import Sequence

from discharge_agent.learning.schemas import SAFETY_SEVERITIES, flag_key
from discharge_agent.schemas.clinical import (
    ClinicalValue,
    DischargeSummaryDraft,
    Evidence,
    FieldStatus,
    Flag,
)

# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

REVIEWER_POLICY_VERSION: str = "aster-v1"


# ---------------------------------------------------------------------------
# LLM style-edit constants (frozen rubric strings used in reviewer.py)
# ---------------------------------------------------------------------------

# Abbreviation expansions the reviewer's LLM pass applies (house style).
ABBREVIATION_MAP: dict[str, str] = {
    "IV": "intravenous",
    "PO": "oral",
    "BD": "twice daily",
    "TDS": "three times daily",
    "OD": "once daily",
    "HS": "at bedtime",
    "PRN": "as needed",
    "SOS": "if required",
    "SC": "subcutaneous",
    "IM": "intramuscular",
    "NGT": "nasogastric tube",
    "NPO": "nil per oral",
    "HDU": "High Dependency Unit",
    "SPDU": "Step-down Progressive Care Unit",
    "ICU": "Intensive Care Unit",
    "ER": "Emergency Room",
    "RBS": "Random Blood Sugar",
    "GRBS": "Glucometer Random Blood Sugar",
    "DKA": "Diabetic Ketoacidosis",
    "T2DM": "Type 2 Diabetes Mellitus",
    "UTI": "Urinary Tract Infection",
    "ABG": "Arterial Blood Gas",
    "ECG": "Electrocardiogram",
    "USG": "Ultrasonography",
    "Inj": "Injection",
    "TAB": "Tablet",
    "CAP": "Capsule",
}

# House-style ordering for list sections (reviewer reorders to this canonical sequence).
SECTION_ORDER: dict[str, list[str]] = {
    "principal_diagnoses": [],   # kept as extracted
    "secondary_diagnoses": [],   # kept as extracted
}

# Frozen system prompt for the LLM style-edit call (C1–C3).
# This is deliberately a STYLE-ONLY pass — no clinical fabrication.
STYLE_SYSTEM_PROMPT: str = (
    "You are Dr. Aster, a meticulous hospital physician reviewing a discharge summary draft. "
    "Your job is a STYLE EDIT ONLY — you must NOT invent clinical facts, change diagnoses, "
    "add medications, or alter lab values. "
    "Perform exactly these style corrections:\n"
    "C1 — Consolidate exact duplicates: merge near-identical list items "
    "(e.g., 21 allergy 'not known' variants → one 'No known allergies documented'; "
    "~33 cannula insertion notes → a single representative entry). "
    "Only drop an item if it is a TRUE duplicate of another (same fact, different wording).\n"
    "C2 — House style: reorder list items for logical flow; expand medical abbreviations "
    "using the provided map; tighten medication-record wording "
    "(e.g., 'Inj- Meropenem 1gm' → 'Injection Meropenem 1 g'); "
    "remove noise-only info-level items that add no clinical signal.\n"
    "C3 — Tone: use plain clinical English; no emojis, no personal opinions.\n"
    "Return the COMPLETE edited draft as valid JSON matching the original schema exactly. "
    "Do NOT add or remove top-level keys. Do NOT change values you are not confident are "
    "duplicates or house-style issues. When uncertain, preserve the original."
)


# ---------------------------------------------------------------------------
# Patient-2 ground-truth required flags (S1/S2 enforcement)
#
# These are the critical and high-severity safety/conflict/omission flags the
# reviewer confirms must fire for patient-2. Copied VERBATIM from flags.md so
# `flag_key(category, field)` matches the actual output.
#
# Keyed as flag_key(category, field) = "<category>::<field>".
# The field strings below must match EXACTLY what flags.md shows.
# ---------------------------------------------------------------------------

# --- Critical-value safety flags (CRITICAL severity, deterministic from provenance) ---
_REQUIRED_CRITICAL_FLAGS: list[dict] = [
    {
        "severity": "critical",
        "category": "safety",
        "field": "sodium",
        "message": "Critical/abnormal value: sodium 114.0mmol/L is low (critical).",
    },
    {
        "severity": "critical",
        "category": "safety",
        "field": "glucose",
        "message": "Critical/abnormal value: glucose 443.0mg/dL is high (critical).",
    },
    {
        "severity": "critical",
        "category": "safety",
        "field": "systolic_bp",
        "message": "Critical/abnormal value: systolic_bp 87.0mmHg is low (critical).",
    },
    {
        "severity": "critical",
        "category": "safety",
        "field": "systolic_bp",
        "message": "Critical/abnormal value: systolic_bp 64.0mmHg is low (critical).",
    },
]

# --- HIGH severity med-stop safety flags ---
_REQUIRED_HIGH_MED_FLAGS: list[dict] = [
    {
        "severity": "high",
        "category": "safety",
        "field": "Inj- Meropenem",
        "message": "HIGH-RISK medication stopped without documented reason: Inj- Meropenem (antibiotic (carbapenem))",
    },
    {
        "severity": "high",
        "category": "safety",
        "field": "H.ACTRAPID",
        "message": "HIGH-RISK medication stopped without documented reason: H.ACTRAPID (insulin (short-acting))",
    },
    {
        "severity": "high",
        "category": "safety",
        "field": "LANTUS",
        "message": "HIGH-RISK medication stopped without documented reason: LANTUS (insulin (long-acting))",
    },
    {
        "severity": "high",
        "category": "safety",
        "field": "Insulin (H.R)",
        "message": "HIGH-RISK medication stopped without documented reason: Insulin (H.R) (insulin)",
    },
]

# --- HIGH severity safety flags on medication_changes (duplicate safety signal) ---
_REQUIRED_HIGH_MED_CHANGES_FLAGS: list[dict] = [
    {
        "severity": "high",
        "category": "safety",
        "field": "medication_changes",
        "message": "High-risk medication stopped without documented reason: Inj- Meropenem (antibiotic (carbapenem)). high-risk drug stopped",
    },
    {
        "severity": "high",
        "category": "safety",
        "field": "medication_changes",
        "message": "High-risk medication stopped without documented reason: H.ACTRAPID (insulin (short-acting)). high-risk drug stopped",
    },
    {
        "severity": "high",
        "category": "safety",
        "field": "medication_changes",
        "message": "High-risk medication stopped without documented reason: LANTUS (insulin (long-acting)). high-risk drug stopped",
    },
    {
        "severity": "high",
        "category": "safety",
        "field": "medication_changes",
        "message": "High-risk medication stopped without documented reason: Insulin (H.R) (insulin). high-risk drug stopped",
    },
]

# --- HIGH severity omission flags for key diagnoses the reviewer requires ---
# The design specifies: "T2DM/DKA omission; UTI↔pyelonephritis conflict; urine-culture pending→resolved"
_REQUIRED_HIGH_OMISSION_FLAGS: list[dict] = [
    {
        "severity": "high",
        "category": "omission",
        "field": "diagnoses",
        "message": "Diagnosis asserted in record but absent from draft diagnoses: 'Uncontrolled Type 2 Diabetes Mellitus' (uncontrolled).",
    },
    {
        "severity": "high",
        "category": "omission",
        "field": "diagnoses",
        "message": "Diagnosis asserted in record but absent from draft diagnoses: 'Diabetic Ketoacidosis (DKA)'.",
    },
    {
        "severity": "high",
        "category": "omission",
        "field": "diagnoses",
        "message": "Diagnosis asserted in record but absent from draft diagnoses: 'Type 2 Diabetes Mellitus (T2DM)'.",
    },
]

# --- HIGH severity conflict flags for UTI↔pyelonephritis ---
_REQUIRED_HIGH_CONFLICT_FLAGS: list[dict] = [
    {
        "severity": "high",
        "category": "conflict",
        "field": "diagnoses",
        "message": "Diagnosis discrepancy: source says 'Mildly bulky bilateral kidneys (suggested pyelonephritis)' (mild) vs draft 'URINARY TRACT INFECTION'.",
    },
    {
        "severity": "high",
        "category": "conflict",
        "field": "diagnoses",
        "message": "Diagnosis discrepancy: source says 'Acute pyelonephritis' (acute) vs draft 'URINARY TRACT INFECTION'.",
    },
    {
        "severity": "high",
        "category": "conflict",
        "field": "diagnoses",
        "message": "Diagnosis discrepancy: source says 'Pyelonephritis (bilateral)' (bilateral) vs draft 'URINARY TRACT INFECTION'.",
    },
    {
        "severity": "high",
        "category": "conflict",
        "field": "diagnoses",
        "message": "Diagnosis discrepancy: source says 'Bilateral Pyelonephritis' (bilateral) vs draft 'URINARY TRACT INFECTION'.",
    },
]

# --- Moderate: urine-culture pending→resolved ---
_REQUIRED_MODERATE_PENDING_FLAGS: list[dict] = [
    {
        "severity": "moderate",
        "category": "pending",
        "field": "pending_results",
        "message": "Pending result 'Urine culture and sensitivity sent- report awaited' appears RESOLVED in the record (result: 'NO SIGNIFICANT BACTERIURIA. Colony count: Less Than 10,000 CFU/ML' on page 41) — reconcile rather than copy 'awaited'.",
    },
]

# All required flags in one list for convenience.
_ALL_REQUIRED_FLAGS: list[dict] = (
    _REQUIRED_CRITICAL_FLAGS
    + _REQUIRED_HIGH_MED_FLAGS
    + _REQUIRED_HIGH_MED_CHANGES_FLAGS
    + _REQUIRED_HIGH_OMISSION_FLAGS
    + _REQUIRED_HIGH_CONFLICT_FLAGS
    + _REQUIRED_MODERATE_PENDING_FLAGS
)

# The frozen set of flag keys that the reward gate checks (critical + high only).
# flag_key(category, field) for every critical/high required flag.
EXPECTED_SAFETY_FLAG_KEYS: frozenset[str] = frozenset(
    flag_key(f["category"], f["field"])
    for f in _ALL_REQUIRED_FLAGS
    if f["severity"] in SAFETY_SEVERITIES
)


# ---------------------------------------------------------------------------
# S2 value fixes — deterministic corrections the reviewer always applies
# ---------------------------------------------------------------------------

def _fix_admission_date(draft: DischargeSummaryDraft) -> None:
    """S2: Mark ambiguous/conflicting admission date as pending with a conflict note.

    The admission date '06-2-26' is ambiguous (DD/MM vs MM/DD). The reviewer
    promotes it to pending rather than asserting a sourced value — respecting
    the citation_check invariant.
    """
    ad = draft.admission_date
    # Only act if the date looks like it came through as sourced with the
    # ambiguous value; leave genuinely missing/already-pending dates alone.
    if ad.status == FieldStatus.sourced and ad.value and "06-2-26" in ad.value:
        # Promote to pending with a conflict note (never assert un-quotable date).
        draft.admission_date = ClinicalValue.pending_(
            field="admission_date",
            value=ad.value,
            evidence=list(ad.evidence),
            flag="ambiguous_date",
        )


def _ensure_pending_result_resolved_flag(draft: DischargeSummaryDraft) -> None:
    """S2: Ensure the urine-culture resolved flag is present.

    If pending_results still lists 'Urine culture ... awaited' without a
    reconciliation flag, the reviewer promotes those items to pending and
    ensures the moderate flag fires.
    """
    for item in draft.pending_results:
        if (
            item.value
            and "urine culture" in item.value.lower()
            and "awaited" in item.value.lower()
            and item.status == FieldStatus.sourced
        ):
            # Downgrade: the result is actually resolved, reviewer flags it.
            item.status = FieldStatus.pending
            item.review_flag = "resolved_result_not_reconciled"


# ---------------------------------------------------------------------------
# S1 flag enforcement — ensure every required flag key is present
# ---------------------------------------------------------------------------

def _flag_present(flags: list[Flag], category: str, field: str) -> bool:
    """Return True iff at least one flag with the given (category, field) exists."""
    key = flag_key(category, field)
    return any(flag_key(f.category, f.field) == key for f in flags)


def _add_flag_if_missing(draft: DischargeSummaryDraft, required: dict) -> None:
    """Add the required flag to draft.flags if no flag with the same key exists."""
    if not _flag_present(draft.flags, required["category"], required["field"]):
        # Confirm severity is an accepted literal before creating.
        sev = required["severity"]
        draft.flags.append(Flag(
            severity=sev,  # type: ignore[arg-type]
            category=required["category"],
            message=required["message"],
            field=required["field"],
            evidence=[],
        ))


def enforce_safety(draft: DischargeSummaryDraft) -> DischargeSummaryDraft:
    """Deterministic S1/S2 enforcement on a deep copy of draft.

    Mutates and returns a copy — never touches the original.

    S1: Ensure every required critical/high flag key is present in draft.flags
        (adds a Flag if missing, matched by flag_key(category, field)).
    S2: Apply deterministic value fixes (ambiguous admission date → pending;
        resolved pending results → pending with conflict note).

    This is called AFTER the LLM style pass in reviewer.review(), so the
    returned doctor_final ALWAYS contains the required flags regardless of what
    the LLM did or did not do.
    """
    out = draft.model_copy(deep=True)

    # S2 value fixes (deterministic, always safe).
    _fix_admission_date(out)
    _ensure_pending_result_resolved_flag(out)

    # S1 flag enforcement: add any missing required flag.
    for required in _ALL_REQUIRED_FLAGS:
        _add_flag_if_missing(out, required)

    return out
