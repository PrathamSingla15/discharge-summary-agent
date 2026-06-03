"""reconcile_medications: deterministic admission->discharge med reconciliation (Req 5).

Reads admission/inpatient meds (state.scratch['admission_medications']) and the draft's
discharge meds, normalizes each to its RxNorm ingredient (knowledge.normalize_drug;
real RxNav swappable), then diffs by ingredient:
    continued | added | stopped | changed   (changed = same drug, different dose/route/freq)
Any add/stop/change WITHOUT a documented reason is flagged for reconciliation. A stopped
HIGH-RISK drug (insulin etc., per knowledge.high_risk_classes) is escalated as a safety
flag — this is the 'insulin dropped despite RBS 496' case. Conflicts are surfaced, never
silently resolved.
"""
from __future__ import annotations

from discharge_agent.contracts import ToolResult
from discharge_agent.knowledge import high_risk_classes, normalize_drug
from discharge_agent.schemas import (
    Evidence,
    Flag,
    MedicationChange,
    MedicationEntry,
    RunState,
)
from discharge_agent.tools._common import log


def _ingredient(m: MedicationEntry) -> str | None:
    if m.rxnorm_ingredient:
        return m.rxnorm_ingredient.strip().lower()
    if m.name and m.name.value:
        ing = normalize_drug(m.name.value).get("ingredient")
        return ing.strip().lower() if ing else None
    return None


def _drug_class(m: MedicationEntry) -> str | None:
    if m.name and m.name.value:
        return normalize_drug(m.name.value).get("drug_class")
    return None


def _display(m: MedicationEntry) -> str:
    return (m.name.value if m.name and m.name.value else _ingredient(m)) or "unknown drug"


def _val(cv) -> str | None:
    return cv.value.strip().lower() if cv and cv.value else None


def _med_evidence(*entries: MedicationEntry) -> list[Evidence]:
    evs: list[Evidence] = []
    for m in entries:
        for cv in (m.name, m.dose, m.route, m.frequency, m.duration):
            evs.extend(cv.evidence)
    return evs


def _is_high_risk(m: MedicationEntry) -> bool:
    cls = _drug_class(m)
    if cls and cls.lower() in {c.lower() for c in high_risk_classes()}:
        return True
    ing = _ingredient(m)
    return bool(ing and "insulin" in ing)


def _attr_deltas(adm: MedicationEntry, dis: MedicationEntry) -> list[str]:
    """List the specific attribute changes (dose/route/frequency) between two entries."""
    deltas: list[str] = []
    for attr, label in (("dose", "dose"), ("route", "route"), ("frequency", "frequency")):
        a, d = _val(getattr(adm, attr)), _val(getattr(dis, attr))
        if a is not None and d is not None and a != d:
            deltas.append(f"{label} {getattr(adm, attr).value} -> {getattr(dis, attr).value}")
    return deltas


def _index_by_ingredient(meds: list[MedicationEntry]) -> dict[str, MedicationEntry]:
    """First mappable entry wins per ingredient (keeps reconciliation 1:1 and deterministic)."""
    idx: dict[str, MedicationEntry] = {}
    for m in meds:
        ing = _ingredient(m)
        if ing and ing not in idx:
            idx[ing] = m
    return idx


async def reconcile_medications(state: RunState, **_: object) -> ToolResult:
    """Diff admission vs discharge meds -> [MedicationChange]; flag unexplained changes.

    Side effects: extends state.draft.medication_changes and appends Flags for each
    unexplained change (high severity for a stopped high-risk drug).
    """
    try:
        admission: list[MedicationEntry] = list(state.scratch.get("admission_medications", []) or [])
        discharge: list[MedicationEntry] = list(state.draft.discharge_medications or [])

        adm_idx = _index_by_ingredient(admission)
        dis_idx = _index_by_ingredient(discharge)

        changes: list[MedicationChange] = []
        new_flags: list[Flag] = []

        # stopped (in admission, not discharge) + changed/continued (in both)
        for ing, adm in adm_idx.items():
            if ing in dis_idx:
                dis = dis_idx[ing]
                deltas = _attr_deltas(adm, dis)
                if deltas:
                    reason = adm.reason_documented or dis.reason_documented
                    flagged = not reason
                    changes.append(MedicationChange(
                        drug=_display(dis), change_type="changed", detail="; ".join(deltas),
                        reason_documented=reason, flagged=flagged, evidence=_med_evidence(adm, dis)))
                    if flagged:
                        new_flags.append(Flag(
                            severity="moderate", category="medication", field=_display(dis),
                            message=f"Medication changed without documented reason: {_display(dis)} ({'; '.join(deltas)})",
                            evidence=_med_evidence(adm, dis)))
                else:
                    changes.append(MedicationChange(
                        drug=_display(dis), change_type="continued", reason_documented=True,
                        flagged=False, evidence=_med_evidence(adm, dis)))
            else:
                high_risk = _is_high_risk(adm)
                reason = adm.reason_documented
                flagged = not reason
                changes.append(MedicationChange(
                    drug=_display(adm), change_type="stopped",
                    detail="high-risk drug stopped" if high_risk else "",
                    reason_documented=reason, flagged=flagged, evidence=_med_evidence(adm)))
                if flagged:
                    new_flags.append(Flag(
                        severity="high" if high_risk else "moderate",
                        category="safety" if high_risk else "medication",
                        field=_display(adm),
                        message=(f"HIGH-RISK medication stopped without documented reason: {_display(adm)}"
                                 f"{' (' + (_drug_class(adm) or 'high-risk') + ')' if high_risk else ''}"
                                 if high_risk else
                                 f"Medication stopped without documented reason: {_display(adm)}"),
                        evidence=_med_evidence(adm)))

        # added (in discharge, not admission)
        for ing, dis in dis_idx.items():
            if ing in adm_idx:
                continue
            reason = dis.reason_documented
            flagged = not reason
            changes.append(MedicationChange(
                drug=_display(dis), change_type="added", reason_documented=reason,
                flagged=flagged, evidence=_med_evidence(dis)))
            if flagged:
                new_flags.append(Flag(
                    severity="moderate", category="medication", field=_display(dis),
                    message=f"Medication added without documented reason: {_display(dis)}",
                    evidence=_med_evidence(dis)))

        state.draft.medication_changes.extend(changes)
        for f in new_flags:
            state.add_flag(f)

        flagged_n = sum(1 for c in changes if c.flagged)
        log("reconcile_medications adm=%d dis=%d -> %d change(s), %d flagged",
            len(admission), len(discharge), len(changes), flagged_n)

        msg = f"{len(changes)} medication change(s); {flagged_n} unexplained/flagged"
        if flagged_n:
            return ToolResult.conflict_(data=changes, message=msg, flagged=flagged_n)
        return ToolResult.ok_(data=changes, message=msg)
    except Exception as e:
        return ToolResult.error_(message=f"reconcile_medications failed: {e}")
