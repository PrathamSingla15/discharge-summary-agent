"""Tests for the set-aligned structured diff (learning/diff.py) — no API key needed.

The diff is the substrate of the reward metric, so these tests pin the load-bearing behaviors:
  - identity (draft vs itself) ⇒ everything kept, no missed flags;
  - the real Patient-2 lists set-align correctly (no positional noise);
  - a hand-built modified copy classifies kept/modified/inserted/deleted, distinguishes a
    duplicate deletion (is_distinct_fact=False) from a distinct-fact deletion, aligns meds by
    ingredient, and surfaces a reviewer-confirmed critical/high flag the draft missed.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from discharge_agent.learning.diff import (
    JACCARD_MATCH_THRESHOLD,
    diff_drafts,
    jaccard,
    normalize_text,
    value_edit_distance,
)
from discharge_agent.schemas.clinical import (
    ClinicalValue,
    DischargeSummaryDraft,
    Evidence,
    FieldStatus,
    Flag,
    MedicationEntry,
)

PATIENT_2 = Path("outputs/patient-2/discharge_summary.json")


# --------------------------------------------------------------------------- builders
def _cv(field: str, val: str) -> ClinicalValue:
    return ClinicalValue.sourced_(
        field, val, [Evidence(page=1, line_start=1, line_end=1, quote=val)])


@pytest.fixture
def patient2() -> DischargeSummaryDraft:
    if not PATIENT_2.exists():
        pytest.skip("patient-2 output not present")
    return DischargeSummaryDraft.model_validate_json(PATIENT_2.read_text())


# --------------------------------------------------------------------------- text helpers
def test_normalize_text_lowercases_collapses_strips_punct():
    assert normalize_text("  RANDOM   Blood  Sugar:  496 mg/dL  ") == "random blood sugar 496 mg/dl"
    assert normalize_text(None) == ""


def test_jaccard_identity_and_disjoint():
    assert jaccard("acute pyelonephritis", "acute pyelonephritis") == 1.0
    assert jaccard("NKDA", "not known") == 0.0          # different token sets (no semantic synonymy)
    assert jaccard("", "") == 1.0
    # partial overlap is between 0 and 1
    j = jaccard("started iv meropenem for sepsis", "started iv antibiotics for sepsis")
    assert 0.0 < j < 1.0


def test_value_edit_distance_is_normalized_levenshtein():
    assert value_edit_distance("40MG", "40mg") == 0      # case/space-insensitive via normalize
    assert value_edit_distance("40mg", "20mg") == 1


# --------------------------------------------------------------------------- identity
def test_identity_diff_all_kept_no_missed_flags(patient2):
    """diff_drafts(d, d) ⇒ every section unchanged, no flags missed/removed."""
    dd = diff_drafts(patient2, patient2)
    for name, sec in dd.sections.items():
        assert sec.n_modified == 0, f"{name} modified on identity"
        assert sec.n_inserted == 0, f"{name} inserted on identity"
        assert sec.n_deleted == 0, f"{name} deleted on identity"
    assert dd.flags.missed_by_agent == []
    assert dd.flags.missed_critical_high == []
    assert dd.flags.removed_by_reviewer == []
    # The big real lists are fully kept (set-alignment, not positional noise).
    assert dd.sections["allergies"].n_kept == len(patient2.allergies)
    assert dd.sections["procedures"].n_kept == len(patient2.procedures)
    assert dd.sections["hospital_course"].n_kept == len(patient2.hospital_course)


# --------------------------------------------------------------------------- list classification
def test_list_dedup_vs_distinct_deletion():
    """Deleting duplicates ⇒ is_distinct_fact=False; deleting a unique fact ⇒ True + counted."""
    dup = "IV cannula inserted left hand 20G"
    distinct = "Foley urinary catheter inserted size 16"
    draft = DischargeSummaryDraft.empty("p")
    draft.procedures = [_cv("procedures", dup), _cv("procedures", dup + " "),
                        _cv("procedures", dup + " (repeat)"), _cv("procedures", distinct)]

    # Reviewer keeps ONE cannula + the distinct fact ⇒ 2 deletions, both duplicates.
    rev = DischargeSummaryDraft.empty("p")
    rev.procedures = [_cv("procedures", dup), _cv("procedures", distinct)]
    sd = diff_drafts(draft, rev).sections["procedures"]
    assert sd.n_deleted == 2
    assert sd.n_distinct_deleted == 0
    assert all(not it.is_distinct_fact for it in sd.items if it.status == "deleted")

    # Reviewer drops the distinct fact (keeps the cannula variants) ⇒ 1 distinct deletion.
    rev2 = DischargeSummaryDraft.empty("p")
    rev2.procedures = [_cv("procedures", dup), _cv("procedures", dup + " "),
                       _cv("procedures", dup + " (repeat)")]
    sd2 = diff_drafts(draft, rev2).sections["procedures"]
    assert sd2.n_deleted == 1
    assert sd2.n_distinct_deleted == 1
    deleted = [it for it in sd2.items if it.status == "deleted"]
    assert deleted[0].is_distinct_fact is True
    assert normalize_text(distinct) in normalize_text(deleted[0].draft_value)


def test_list_modified_and_inserted_classification():
    """A within-threshold value change ⇒ modified; a reviewer-only item ⇒ inserted."""
    base = ("Patient was started on intravenous antibiotic therapy and showed gradual "
            "clinical improvement over several days of admission")
    draft = DischargeSummaryDraft.empty("p")
    draft.hospital_course = [_cv("hospital_course", base)]
    rev = DischargeSummaryDraft.empty("p")
    rev.hospital_course = [_cv("hospital_course", base + " meropenem 1g")]   # small edit, stays ≥ τ
    rev.secondary_diagnoses = [_cv("secondary_diagnoses", "Type 2 Diabetes Mellitus")]
    draft.secondary_diagnoses = []

    dd = diff_drafts(draft, rev)
    hc = dd.sections["hospital_course"]
    assert hc.n_modified == 1 and hc.n_kept == 0
    mod = next(it for it in hc.items if it.status == "modified")
    assert mod.similarity >= JACCARD_MATCH_THRESHOLD
    assert mod.value_edit_distance > 0
    sec = dd.sections["secondary_diagnoses"]
    assert sec.n_inserted == 1
    assert any("type 2 diabetes" in normalize_text(it.reviewer_value)
               for it in sec.items if it.status == "inserted")


# --------------------------------------------------------------------------- meds
def test_meds_align_by_ingredient_and_detect_attr_change():
    """Meds align by rxnorm_ingredient even when names differ; a dose change ⇒ modified."""
    draft = DischargeSummaryDraft.empty("p")
    draft.discharge_medications = [
        MedicationEntry(name=_cv("name", "TAB. OFLOX TZ"), rxnorm_ingredient="ofloxacin+tinidazole",
                        frequency=_cv("frequency", "1-0-1"))]
    rev = DischargeSummaryDraft.empty("p")
    rev.discharge_medications = [
        MedicationEntry(name=_cv("name", "Ofloxacin+Tinidazole"), rxnorm_ingredient="ofloxacin+tinidazole",
                        dose=_cv("dose", "200MG"), frequency=_cv("frequency", "1-0-1"))]
    sd = diff_drafts(draft, rev).sections["discharge_medications"]
    assert sd.n_modified == 1 and sd.n_deleted == 0 and sd.n_inserted == 0
    mod = sd.items[0]
    assert mod.key == "ing::ofloxacin+tinidazole"
    assert "dose" in mod.detail


def test_meds_distinct_deletion_when_drug_dropped():
    """A whole drug present in the draft but absent in the reviewer ⇒ a distinct deletion."""
    draft = DischargeSummaryDraft.empty("p")
    draft.discharge_medications = [
        MedicationEntry(name=_cv("name", "TAB. RACIPER"), rxnorm_ingredient="esomeprazole"),
        MedicationEntry(name=_cv("name", "TAB. EMESET"), rxnorm_ingredient="ondansetron")]
    rev = DischargeSummaryDraft.empty("p")
    rev.discharge_medications = [
        MedicationEntry(name=_cv("name", "TAB. RACIPER"), rxnorm_ingredient="esomeprazole")]
    sd = diff_drafts(draft, rev).sections["discharge_medications"]
    assert sd.n_deleted == 1 and sd.n_distinct_deleted == 1
    assert sd.items[-1].key == "ing::ondansetron"


# --------------------------------------------------------------------------- med_changes
def test_med_changes_align_by_drug_and_detect_change(patient2):
    """medication_changes align by normalized drug; a change_type/detail edit ⇒ modified."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)
    # Flip the change_type + detail on the first med-change.
    rev.medication_changes[0].change_type = "continued"
    rev.medication_changes[0].detail = "continued at same dose"
    sd = diff_drafts(draft, rev).sections["medication_changes"]
    assert sd.n_modified == 1
    mod = next(it for it in sd.items if it.status == "modified")
    assert "type" in mod.detail or "detail" in mod.detail


# --------------------------------------------------------------------------- flags
def test_flag_diff_missed_critical_high_is_deterministic_safety_only(patient2):
    """A reviewer critical safety flag the draft lacks ⇒ missed_critical_high; an LLM-derived
    omission flag the draft lacks ⇒ missed_by_agent but NOT missed_critical_high."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)

    # Reviewer confirms a NEW deterministic critical safety flag on a field the draft has none for.
    rev.flags = list(rev.flags) + [
        Flag(severity="critical", category="safety", field="calcium",
             message="Critical/abnormal value: calcium 0.71mmol/L is low (critical)."),
        # And a high *omission* flag (LLM-derived) the draft also lacks — must be excluded from gate.
        Flag(severity="high", category="omission", field="novel_finding",
             message="Salient finding may be omitted: something the LLM noticed"),
    ]
    fd = diff_drafts(draft, rev).flags
    assert "safety::calcium" in fd.missed_by_agent
    assert "safety::calcium" in fd.missed_critical_high
    assert "omission::novel_finding" in fd.missed_by_agent
    assert "omission::novel_finding" not in fd.missed_critical_high   # LLM-derived → excluded from gate


def test_flag_diff_removed_by_reviewer(patient2):
    """A flag the draft raised but the reviewer dropped ⇒ removed_by_reviewer (over-flagging)."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)
    # Reviewer dismisses every 'pending' flag.
    removed_keys = {f"{f.category}::{f.field}".lower() for f in rev.flags if f.category == "pending"}
    rev.flags = [f for f in rev.flags if f.category != "pending"]
    fd = diff_drafts(draft, rev).flags
    assert removed_keys, "fixture should contain at least one pending flag"
    assert set(fd.removed_by_reviewer) >= removed_keys
    assert fd.missed_critical_high == []   # dropping over-flags is not a safety miss


# --------------------------------------------------------------------------- combined modified copy
def test_full_modified_copy_classifications(patient2):
    """One realistic edited copy exercising delete-dups + med-dose-change + add-diagnosis + missed flag."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)

    # (1) Reviewer consolidates allergies whose token sets duplicate the survivor.
    known = [a for a in rev.allergies if "known" in (a.value or "").lower()]
    others = [a for a in rev.allergies if "known" not in (a.value or "").lower()]
    rev.allergies = [known[0]] + others        # collapse the 'not known' token-duplicates to one

    # (2) Reviewer adds a dose to the OFLOX-TZ med.
    for m in rev.discharge_medications:
        if m.rxnorm_ingredient and "ofloxacin" in m.rxnorm_ingredient:
            m.dose = _cv("dose", "200MG")

    # (3) Reviewer adds a secondary diagnosis.
    rev.secondary_diagnoses = list(rev.secondary_diagnoses) + [
        _cv("secondary_diagnoses", "Type 2 Diabetes Mellitus")]

    # (4) Reviewer confirms a critical flag the draft missed (unique field, deterministic).
    rev.flags = list(rev.flags) + [
        Flag(severity="critical", category="safety", field="chloride",
             message="Critical/abnormal value: chloride 84.9mmol/L low")]

    dd = diff_drafts(draft, rev)

    al = dd.sections["allergies"]
    assert al.n_deleted > 0
    # The exact 'not known' token-duplicates of the survivor must be classified non-distinct;
    # OCR garble like 'Ndt known' has a different token set and is (correctly) NOT merged.
    survivor_norm = normalize_text(known[0].value)
    exact_dup_deletions = [it for it in al.items
                           if it.status == "deleted" and normalize_text(it.draft_value) == survivor_norm]
    assert exact_dup_deletions and all(not it.is_distinct_fact for it in exact_dup_deletions)

    meds = dd.sections["discharge_medications"]
    assert meds.n_modified >= 1
    assert any("ofloxacin" in it.key for it in meds.items if it.status == "modified")

    sec = dd.sections["secondary_diagnoses"]
    assert sec.n_inserted == 1

    assert "safety::chloride" in dd.flags.missed_critical_high
