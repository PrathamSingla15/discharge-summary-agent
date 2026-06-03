"""Shared Part-2 data contracts: the structured diff, the reward vector, and the playbook.

Every learning module builds against these types. They are deliberately small, typed, and
JSON-serializable (Pydantic v2, like the Part-1 schemas) so artifacts are diffable/replayable.

THE REWARD (the centerpiece, design_part2.md §7):
    r_section = SAFETY_GATE × ( w_f·faithfulness + w_c·completeness + w_e·(1 − edit_burden) )
    r_total   = mean over scored sections                                   (∈ [0, 1])
  - SAFETY_GATE ∈ {0,1} is MULTIPLICATIVE — any safety violation zeros the reward
    (lexicographic dominance; never a weighted term that style gains can buy back).
  - faithfulness/completeness ∈ [0,1] are "higher is better"; edit_burden ∈ [0,1] is
    "lower is better" (0 = reviewer changed nothing), so it enters as (1 − edit_burden).
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

# Default reward weights — faithfulness ≥ completeness > edit_burden (safety is the GATE,
# not a weight). Sum to 1.0 so r_section ∈ [0,1]. (User-tunable; see design_part2.md §7.3.)
DEFAULT_WEIGHTS: dict[str, float] = {"faithfulness": 0.45, "completeness": 0.35, "edit_burden": 0.20}

# The 10 draft sections the diff/reward operate over (keys of DischargeSummaryDraft of interest).
SCALAR_SECTIONS = ("admission_date", "discharge_date", "discharge_condition")
DEMOGRAPHIC_LEAVES = ("name", "age", "sex", "mrn", "weight")
LIST_SECTIONS = ("principal_diagnoses", "secondary_diagnoses", "hospital_course",
                 "procedures", "allergies", "follow_up", "pending_results")
MED_SECTION = "discharge_medications"
MED_CHANGES_SECTION = "medication_changes"

# Flag handling shared across the diff (reward-dev), the reviewer's safety enforcement
# (reviewer-dev), and the promotion gate (loop-dev) — one key function so they align.
SAFETY_SEVERITIES = ("critical", "high")
LLM_DERIVED_FLAG_CATEGORIES = frozenset({"omission", "unverified"})  # nondeterministic → excluded from the safety GATE


def flag_key(category: str, field: str) -> str:
    """Stable alignment key for flags (diff alignment, reviewer enforcement, gate frozen-suite)."""
    return f"{(category or '').strip().lower()}::{(field or '').strip().lower()}"


# --------------------------------------------------------------------------- structured diff
ItemStatus = Literal["kept", "modified", "inserted", "deleted"]
# kept     : matched draft↔reviewer item, values equal after normalization (no edit burden)
# modified : matched item but the value changed (reviewer edited it)
# inserted : present only in the reviewer's output (reviewer ADDED it)
# deleted  : present only in the draft (reviewer REMOVED it, e.g. a duplicate)


class ItemDiff(BaseModel):
    """One aligned item within a section diff."""
    model_config = {"extra": "forbid"}
    status: ItemStatus
    key: str = ""                       # alignment key (rxnorm ingredient for meds; normalized text otherwise)
    draft_value: Optional[str] = None
    reviewer_value: Optional[str] = None
    similarity: float = 0.0             # token-Jaccard of the matched pair (0.0 for inserted/deleted)
    value_edit_distance: int = 0        # Levenshtein over the value strings (matched pairs)
    is_distinct_fact: bool = False      # for a deleted item: was it a UNIQUE fact (not a duplicate)? (completeness)
    detail: str = ""                    # optional per-item note


class SectionDiff(BaseModel):
    """The diff of one draft section."""
    model_config = {"extra": "forbid"}
    section: str
    kind: Literal["scalar", "list", "meds", "flags"] = "list"
    items: list[ItemDiff] = Field(default_factory=list)
    n_kept: int = 0
    n_modified: int = 0
    n_inserted: int = 0
    n_deleted: int = 0
    n_distinct_deleted: int = 0         # deletions that were unique facts (penalized by completeness)
    note: str = ""                      # short human summary, e.g. "reviewer deleted 28/34 as duplicates"


class FlagDiff(BaseModel):
    """Flag-set comparison: which reviewer-confirmed flags the candidate failed to raise."""
    model_config = {"extra": "forbid"}
    kept: list[str] = Field(default_factory=list)            # flags present in both (by key)
    removed_by_reviewer: list[str] = Field(default_factory=list)  # over-flagging the reviewer dismissed
    missed_by_agent: list[str] = Field(default_factory=list)      # reviewer-confirmed flags the agent did NOT raise
    missed_critical_high: list[str] = Field(default_factory=list)  # the SAFETY-relevant subset of missed_by_agent


class DraftDiff(BaseModel):
    """The full structured diff of (draft, reviewer-final)."""
    model_config = {"extra": "forbid"}
    sections: dict[str, SectionDiff] = Field(default_factory=dict)
    flags: FlagDiff = Field(default_factory=FlagDiff)


# --------------------------------------------------------------------------- reward
class SectionReward(BaseModel):
    """Per-section reward breakdown."""
    model_config = {"extra": "forbid"}
    section: str = ""
    safety_gate: float = 1.0            # {0,1}
    faithfulness: float = 1.0           # [0,1] higher better
    completeness: float = 1.0           # [0,1] higher better
    edit_burden: float = 0.0            # [0,1] lower better (0 = no edits)
    section_match_rate: float = 1.0     # [0,1] kept-with-equal-value / max(|draft|,|reviewer|)
    r_section: float = 0.0              # gate × (w_f·faith + w_c·complete + w_e·(1−edit_burden))


class RewardResult(BaseModel):
    """The reward vector for a (draft, reviewer-final) pair — the headline metric object."""
    model_config = {"extra": "forbid"}
    r_total: float = 0.0               # mean section r_section, ∈ [0,1]  (the headline number)
    safety_gate: float = 1.0           # AND over sections: 0 if ANY safety violation anywhere
    faithfulness: float = 1.0          # mean over sections
    completeness: float = 1.0          # mean over sections
    edit_burden: float = 0.0           # mean over sections (the "edit burden" curve number)
    section_match_rate: float = 1.0    # mean over sections
    per_section: dict[str, SectionReward] = Field(default_factory=dict)
    safety_violations: list[str] = Field(default_factory=list)  # human-readable reasons the gate fired
    feedback: str = ""                 # DETERMINISTIC textual feedback for the reflector (per-section dominant edits)
    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def summary_line(self) -> str:
        return (f"R={self.r_total:.3f} | gate={self.safety_gate:.0f} faith={self.faithfulness:.3f} "
                f"complete={self.completeness:.3f} edit_burden={self.edit_burden:.3f} "
                f"match={self.section_match_rate:.3f}")


# --------------------------------------------------------------------------- playbook (the learned lessons)
class PlaybookLesson(BaseModel):
    """One reflection lesson: a surgical correction to a single prompt module.

    Produced by the reflector (Reflexion/GEPA). ``new_prompt_text`` is the operative
    result — the full replacement prompt text for ``module`` that the orchestrator installs
    as a PromptBook override. The other fields are the human-readable, auditable rationale.
    """
    model_config = {"extra": "forbid"}
    module: str                        # a PromptBook module-id, e.g. "extract.procedures"
    diagnosis: str = ""                # ONE sentence: the single worst weakness observed
    corrected_behavior: str = ""       # the surgical instruction added/changed
    new_prompt_text: str = ""          # the resulting full prompt text for `module` (the override)
    axis: str = ""                     # which reward axis this targets (faithfulness|completeness|edit_burden)
    safety_relevant: bool = False
    provenance: str = ""               # which (draft,edited) pair/patient taught this
    iteration: int = 0


class Playbook(BaseModel):
    """The accumulated, versioned, human-vetoable correction memory."""
    model_config = {"extra": "forbid"}
    lessons: list[PlaybookLesson] = Field(default_factory=list)

    def add(self, lesson: PlaybookLesson) -> None:
        self.lessons.append(lesson)

    def for_module(self, module_id: str) -> list[PlaybookLesson]:
        return [le for le in self.lessons if le.module == module_id]

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "Playbook":
        return cls.model_validate_json(Path(path).read_text())
