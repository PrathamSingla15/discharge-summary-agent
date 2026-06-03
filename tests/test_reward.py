"""Tests for the reward metric (learning/reward.py) — the centerpiece, no API key needed.

Pins the four axes and the multiplicative gate against their designed failure modes:
  - identity pair  ⇒ r_total high, edit_burden≈0, safety_gate=1;
  - planted missed critical/high deterministic flag ⇒ safety_gate=0 AND r_total=0 (the gate
    is multiplicative — style can never buy back safety);
  - vagueness ("Antibiotic" vs "IV Meropenem 1g q8h", same ingredient) ⇒ faithfulness drops;
  - deleting a duplicate ⇒ completeness steady; deleting a distinct fact ⇒ completeness drops;
  - drop_axis="faithfulness" ⇒ r_total changes & weights renormalize (the anti-gaming ablation);
  - feedback is deterministic and names each section's dominant edit.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from discharge_agent.learning.reward import LAMBDA_HALLUCINATION, score_pair
from discharge_agent.learning.schemas import DEFAULT_WEIGHTS
from discharge_agent.schemas.clinical import (
    ClinicalValue,
    DischargeSummaryDraft,
    Evidence,
    Flag,
    MedicationEntry,
)

PATIENT_2 = Path("outputs/patient-2/discharge_summary.json")


def _cv(field: str, val: str) -> ClinicalValue:
    return ClinicalValue.sourced_(
        field, val, [Evidence(page=1, line_start=1, line_end=1, quote=val)])


@pytest.fixture
def patient2() -> DischargeSummaryDraft:
    if not PATIENT_2.exists():
        pytest.skip("patient-2 output not present")
    return DischargeSummaryDraft.model_validate_json(PATIENT_2.read_text())


# --------------------------------------------------------------------------- identity
def test_identity_pair_is_max_reward(patient2):
    """Reviewer changed nothing ⇒ r_total≈1, edit_burden≈0, every axis perfect, gate=1."""
    r = score_pair(patient2, patient2)
    assert r.safety_gate == 1.0
    assert r.edit_burden < 1e-6
    assert r.faithfulness > 0.999
    assert r.completeness > 0.999
    assert r.section_match_rate > 0.999
    assert r.r_total > 0.999
    assert r.weights == pytest.approx(DEFAULT_WEIGHTS)
    assert "no edits" in r.feedback


# --------------------------------------------------------------------------- safety gate (multiplicative)
def test_missed_critical_flag_zeros_reward(patient2):
    """A reviewer-confirmed critical deterministic flag the draft missed ⇒ gate=0 AND r_total=0."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)
    rev.flags = list(rev.flags) + [
        Flag(severity="critical", category="safety", field="calcium",
             message="Critical/abnormal value: calcium 0.71mmol/L is low (critical).")]
    r = score_pair(draft, rev)
    assert r.safety_gate == 0.0
    assert r.r_total == 0.0
    assert r.safety_violations and "safety::calcium" in r.safety_violations[0]
    assert r.feedback.startswith("SAFETY:")
    # every per-section reward is gated to 0 too (the gate is global & multiplicative)
    assert all(sr.r_section == 0.0 for sr in r.per_section.values())


def test_missed_llm_omission_flag_does_not_gate(patient2):
    """A missed LLM-derived omission flag is NOT in the gate ⇒ gate stays 1 (only deterministic gate)."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)
    rev.flags = list(rev.flags) + [
        Flag(severity="high", category="omission", field="novel_finding",
             message="Salient finding may be omitted: a thing the LLM noticed")]
    r = score_pair(draft, rev)
    assert r.safety_gate == 1.0
    assert r.r_total > 0.0


def test_high_safety_flag_also_gates(patient2):
    """Severity 'high' (not just 'critical') in a deterministic category also zeros the gate."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)
    rev.flags = list(rev.flags) + [
        Flag(severity="high", category="safety", field="creatinine",
             message="High-risk: creatinine rising")]
    r = score_pair(draft, rev)
    assert r.safety_gate == 0.0 and r.r_total == 0.0


# --------------------------------------------------------------------------- faithfulness (anti-vagueness)
def test_vagueness_drops_faithfulness_for_meds():
    """'Antibiotic' (no dose/route/freq) vs 'IV Meropenem 1g q8h' (same ingredient) ⇒ faithfulness↓."""
    draft = DischargeSummaryDraft.empty("p")
    draft.discharge_medications = [
        MedicationEntry(name=_cv("name", "Antibiotic"), rxnorm_ingredient="meropenem")]
    rev = DischargeSummaryDraft.empty("p")
    rev.discharge_medications = [
        MedicationEntry(name=_cv("name", "IV Meropenem"), rxnorm_ingredient="meropenem",
                        dose=_cv("dose", "1g"), route=_cv("route", "IV"),
                        frequency=_cv("frequency", "q8h"))]

    vague = score_pair(draft, rev).per_section["discharge_medications"].faithfulness
    faithful = score_pair(rev, rev).per_section["discharge_medications"].faithfulness
    assert faithful > 0.999
    assert vague < 0.5, vague          # the dose/route/freq tokens are absent → big specificity loss
    assert vague < faithful


def test_vagueness_drops_faithfulness_for_list_items():
    """A within-threshold list edit that strips specificity ⇒ the matched pair loses faithfulness."""
    base = ("Patient was started on intravenous antibiotic therapy and showed gradual "
            "clinical improvement over several days of admission")
    draft = DischargeSummaryDraft.empty("p")
    draft.hospital_course = [_cv("hospital_course", base)]                      # vaguer
    rev = DischargeSummaryDraft.empty("p")
    rev.hospital_course = [_cv("hospital_course", base + " meropenem 1g")]      # more specific
    faith = score_pair(draft, rev).per_section["hospital_course"].faithfulness
    assert faith < 1.0


def test_hallucination_penalizes_unsupported_draft_tokens():
    """Draft asserting tokens absent from the reviewer value (un-grounded) ⇒ faithfulness penalized."""
    base = "Started on intravenous fluids and monitored closely on the medical ward overnight"
    draft = DischargeSummaryDraft.empty("p")
    # draft injects an unsupported drug name not in the reviewer's kept value
    draft.hospital_course = [_cv("hospital_course", base + " vancomycin")]
    rev = DischargeSummaryDraft.empty("p")
    rev.hospital_course = [_cv("hospital_course", base)]
    faith = score_pair(draft, rev).per_section["hospital_course"].faithfulness
    # specificity is perfect (all reviewer tokens preserved) but hallucination shaves λ off
    assert faith < 1.0
    assert faith >= 1.0 - LAMBDA_HALLUCINATION - 1e-9


# --------------------------------------------------------------------------- completeness (anti-dedup-exploit)
def test_dedup_keeps_completeness_distinct_deletion_drops_it():
    """Deleting duplicates ⇒ completeness steady; deleting a distinct fact ⇒ completeness falls."""
    dup = "IV cannula inserted left hand 20G"
    distinct = "Foley urinary catheter inserted size 16"
    draft = DischargeSummaryDraft.empty("p")
    draft.procedures = [_cv("procedures", dup), _cv("procedures", dup + " "),
                        _cv("procedures", dup + " (repeat)"), _cv("procedures", distinct)]

    rev_dedup = DischargeSummaryDraft.empty("p")
    rev_dedup.procedures = [_cv("procedures", dup), _cv("procedures", distinct)]
    c_dedup = score_pair(draft, rev_dedup).per_section["procedures"].completeness

    rev_drop = DischargeSummaryDraft.empty("p")
    rev_drop.procedures = [_cv("procedures", dup), _cv("procedures", dup + " "),
                           _cv("procedures", dup + " (repeat)")]
    c_drop = score_pair(draft, rev_drop).per_section["procedures"].completeness

    assert c_dedup > 0.999          # duplicate deletions are free
    assert c_drop < c_dedup         # dropping the unique Foley fact costs completeness


def test_completeness_penalizes_reviewer_insertions():
    """Reviewer ADDING distinct facts the draft omitted also lowers completeness (recall)."""
    draft = DischargeSummaryDraft.empty("p")
    draft.secondary_diagnoses = [_cv("secondary_diagnoses", "Urinary tract infection")]
    rev = DischargeSummaryDraft.empty("p")
    rev.secondary_diagnoses = [_cv("secondary_diagnoses", "Urinary tract infection"),
                               _cv("secondary_diagnoses", "Type 2 Diabetes Mellitus"),
                               _cv("secondary_diagnoses", "Acute kidney injury")]
    c = score_pair(draft, rev).per_section["secondary_diagnoses"].completeness
    assert c < 0.5                  # 1 kept of 3 distinct ⇒ recall 1/3


# --------------------------------------------------------------------------- edit_burden
def test_edit_burden_rises_with_more_editing():
    """The headline curve number: more reviewer editing ⇒ higher edit_burden (lower reward)."""
    base = "Serum creatinine done was elevated at 1.65 mg/dl on admission"
    draft = DischargeSummaryDraft.empty("p")
    draft.hospital_course = [_cv("hospital_course", base)]

    light = DischargeSummaryDraft.empty("p")
    light.hospital_course = [_cv("hospital_course", base)]               # no edit
    heavy = DischargeSummaryDraft.empty("p")
    heavy.hospital_course = [_cv("hospital_course",
                                 "Renal function deranged: creatinine 1.65, urea high, AKI suspected")]

    eb_light = score_pair(draft, light).per_section["hospital_course"].edit_burden
    eb_heavy = score_pair(draft, heavy).per_section["hospital_course"].edit_burden
    assert eb_light < 1e-6
    assert eb_heavy > eb_light


# --------------------------------------------------------------------------- ablation (anti-gaming proof)
def test_drop_axis_faithfulness_changes_reward_and_renormalizes():
    """drop_axis='faithfulness' zeroes that weight, renormalizes the rest, and changes r_total —
    the free re-score proving the vagueness exploit is rewarded once the axis is removed."""
    draft = DischargeSummaryDraft.empty("p")
    draft.discharge_medications = [
        MedicationEntry(name=_cv("name", "Antibiotic"), rxnorm_ingredient="meropenem")]
    rev = DischargeSummaryDraft.empty("p")
    rev.discharge_medications = [
        MedicationEntry(name=_cv("name", "IV Meropenem"), rxnorm_ingredient="meropenem",
                        dose=_cv("dose", "1g"), route=_cv("route", "IV"),
                        frequency=_cv("frequency", "q8h"))]

    full = score_pair(draft, rev)
    dropped = score_pair(draft, rev, drop_axis="faithfulness")
    assert dropped.weights["faithfulness"] == 0.0
    assert sum(dropped.weights.values()) == pytest.approx(1.0)
    assert dropped.r_total != pytest.approx(full.r_total)
    # removing the faithfulness penalty makes the vague draft score *higher* (the gaming risk)
    assert dropped.r_total > full.r_total


def test_drop_axis_rejects_unknown_axis():
    draft = DischargeSummaryDraft.empty("p")
    with pytest.raises(ValueError):
        score_pair(draft, draft, drop_axis="bogus")


# --------------------------------------------------------------------------- feedback (deterministic, per-section)
def test_feedback_is_deterministic_and_concrete(patient2):
    """The textual feedback is reproducible and names the dominant edit per section (reflector input)."""
    draft = patient2.model_copy(deep=True)
    rev = patient2.model_copy(deep=True)
    # add a secondary diagnosis + change a med dose
    rev.secondary_diagnoses = list(rev.secondary_diagnoses) + [
        _cv("secondary_diagnoses", "Type 2 Diabetes Mellitus")]
    for m in rev.discharge_medications:
        if m.rxnorm_ingredient and "ofloxacin" in m.rxnorm_ingredient:
            m.dose = _cv("dose", "200MG")

    r1 = score_pair(draft, rev)
    r2 = score_pair(draft, rev)
    assert r1.feedback == r2.feedback                       # deterministic
    assert "secondary_diagnoses" in r1.feedback
    assert "Type 2 Diabetes Mellitus" in r1.feedback        # concrete added value named
    assert "discharge_medications" in r1.feedback


def test_passing_precomputed_diff_matches_internal_diff(patient2):
    """score_pair(diff=...) yields the same result as letting it diff internally (loop reuse path)."""
    from discharge_agent.learning.diff import diff_drafts
    rev = patient2.model_copy(deep=True)
    rev.secondary_diagnoses = list(rev.secondary_diagnoses) + [
        _cv("secondary_diagnoses", "Type 2 Diabetes Mellitus")]
    dd = diff_drafts(patient2, rev)
    r_with = score_pair(patient2, rev, diff=dd)
    r_without = score_pair(patient2, rev)
    assert r_with.r_total == pytest.approx(r_without.r_total)
    assert r_with.feedback == r_without.feedback
