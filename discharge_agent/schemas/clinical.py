"""Core clinical data model. The 'source-or-flag' invariant is enforced here by validators.

Every clinical value is either:
  - sourced     (carries >=1 Evidence span), or
  - missing     (not in any source; value must be None), or
  - pending     (found but unverified / low-confidence -> review), or
  - conflicting (sources disagree; carries the alternatives).

A value that claims to be `sourced` without evidence is structurally rejected.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FieldStatus(str, Enum):
    sourced = "sourced"
    missing = "missing"
    pending = "pending"
    conflicting = "conflicting"


class Evidence(BaseModel):
    """A pointer back to the exact source location supporting a value."""
    model_config = ConfigDict(extra="forbid")
    doc_id: str = ""
    page: int = 0          # 1-based page number in the source PDF
    line_start: int = 0
    line_end: int = 0
    quote: str = ""        # exact source text; verified vs the provenance index by the citation guardrail


class ClinicalValue(BaseModel):
    """A single extracted field with provenance + status. The atomic unit of the draft."""
    model_config = ConfigDict(extra="forbid")
    field: str = ""                                  # field name (for flags/trace/render)
    value: Optional[str] = None
    status: FieldStatus = FieldStatus.missing
    evidence: list[Evidence] = Field(default_factory=list)
    confidence: Optional[float] = None               # flag prioritization only, never a silent filter
    conflict: Optional[list["ClinicalValue"]] = None  # the disagreeing alternatives, iff conflicting
    review_flag: Optional[str] = None                # unverified | low_confidence | conflict | safety | ambiguous_date | ...

    @model_validator(mode="after")
    def _enforce_invariant(self) -> "ClinicalValue":
        if self.status == FieldStatus.sourced and not self.evidence:
            raise ValueError(f"sourced value for '{self.field}' must carry >=1 evidence span")
        if self.status == FieldStatus.missing and self.value is not None:
            raise ValueError(f"missing field '{self.field}' must not carry a value")
        if self.status == FieldStatus.conflicting and not self.conflict:
            raise ValueError(f"conflicting field '{self.field}' requires conflict alternatives")
        return self

    # --- convenience constructors ---
    @classmethod
    def sourced_(cls, field: str, value: str, evidence: list[Evidence], confidence: float | None = None) -> "ClinicalValue":
        return cls(field=field, value=value, status=FieldStatus.sourced, evidence=evidence, confidence=confidence)

    @classmethod
    def missing_(cls, field: str, flag: str = "missing") -> "ClinicalValue":
        return cls(field=field, value=None, status=FieldStatus.missing, review_flag=flag)

    @classmethod
    def pending_(cls, field: str, value: str | None = None, evidence: list[Evidence] | None = None,
                 flag: str = "unverified", confidence: float | None = None) -> "ClinicalValue":
        return cls(field=field, value=value, status=FieldStatus.pending, evidence=evidence or [],
                   review_flag=flag, confidence=confidence)

    @classmethod
    def conflicting_(cls, field: str, alternatives: list["ClinicalValue"], flag: str = "conflict") -> "ClinicalValue":
        return cls(field=field, value=None, status=FieldStatus.conflicting, conflict=alternatives, review_flag=flag)


class MedicationEntry(BaseModel):
    """One medication, captured field-by-field so changes are detectable per attribute."""
    model_config = ConfigDict(extra="forbid")
    name: ClinicalValue
    rxnorm_ingredient: Optional[str] = None
    dose: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("dose"))
    route: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("route"))
    frequency: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("frequency"))
    duration: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("duration"))
    change_type: Literal["continued", "added", "stopped", "changed", "unknown"] = "unknown"
    reason_documented: bool = False
    source_phase: Literal["admission", "discharge", "inpatient", "unknown"] = "unknown"
    notes: str = ""


class MedicationChange(BaseModel):
    """A reconciled admission->discharge change. `flagged=True` means unexplained -> needs review."""
    model_config = ConfigDict(extra="forbid")
    drug: str
    change_type: Literal["added", "stopped", "changed", "continued"]
    detail: str = ""                       # e.g. "dose 40mg -> 20mg", "route IV -> PO"
    reason_documented: bool = False
    flagged: bool = False
    evidence: list[Evidence] = Field(default_factory=list)


class Demographics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("name"))
    age: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("age"))
    sex: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("sex"))
    mrn: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("mrn"))
    weight: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("weight"))


class Conflict(BaseModel):
    """A surfaced disagreement between sources. Recorded, never silently resolved."""
    model_config = ConfigDict(extra="forbid")
    field: str
    kind: str = ""                          # diagnosis_severity | lab_value | date | med_change | other
    values: list[ClinicalValue] = Field(default_factory=list)
    note: str = ""


class Flag(BaseModel):
    """A clinician-review item: the do-not-bury surface."""
    model_config = ConfigDict(extra="forbid")
    severity: Literal["info", "low", "moderate", "high", "critical"] = "info"
    category: str = "info"                  # missing|pending|conflict|safety|omission|ambiguous_date|extraction_failed|budget|interaction|unverified|low_confidence
    message: str = ""
    field: str = ""
    evidence: list[Evidence] = Field(default_factory=list)


class DischargeSummaryDraft(BaseModel):
    """The Part-1 output: all 10 required sections. Always a DRAFT (finalized is frozen False)."""
    model_config = ConfigDict(extra="forbid")
    patient_id: str = ""
    demographics: Demographics = Field(default_factory=Demographics)
    admission_date: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("admission_date"))
    discharge_date: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("discharge_date"))
    principal_diagnoses: list[ClinicalValue] = Field(default_factory=list)
    secondary_diagnoses: list[ClinicalValue] = Field(default_factory=list)
    hospital_course: list[ClinicalValue] = Field(default_factory=list)   # list of sourced claims (anti-omission), not one blob
    procedures: list[ClinicalValue] = Field(default_factory=list)
    discharge_medications: list[MedicationEntry] = Field(default_factory=list)
    medication_changes: list[MedicationChange] = Field(default_factory=list)
    allergies: list[ClinicalValue] = Field(default_factory=list)         # "not known" preserved verbatim, never -> NKDA
    follow_up: list[ClinicalValue] = Field(default_factory=list)
    pending_results: list[ClinicalValue] = Field(default_factory=list)
    discharge_condition: ClinicalValue = Field(default_factory=lambda: ClinicalValue.missing_("discharge_condition"))
    conflicts: list[Conflict] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    finalized: Literal[False] = False

    @classmethod
    def empty(cls, patient_id: str = "") -> "DischargeSummaryDraft":
        """A blank draft with every scalar field pre-set to missing (the agent fills it in)."""
        return cls(patient_id=patient_id)


# Resolve the self-reference in ClinicalValue.conflict
ClinicalValue.model_rebuild()
