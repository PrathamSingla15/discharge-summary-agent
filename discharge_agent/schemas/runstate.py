"""RunState: the agent's working memory + the serializable audit object. Carried through the FSM."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from discharge_agent.schemas.clinical import Conflict, DischargeSummaryDraft, Flag
from discharge_agent.schemas.provenance import ProvenanceIndex


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int
    action: str                          # read_document|extract_field|reconcile|drug_interaction_lookup|verify|escalate|...
    args: dict = Field(default_factory=dict)
    rationale: str = ""
    status: Literal["pending", "done", "failed", "skipped"] = "pending"


class RunState(BaseModel):
    """All mutable state for one patient run. `provenance` is excluded from trace dumps (it is large)."""
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    patient_id: str = ""
    source_path: str = ""
    goal: str = "Produce a structured, clinically-safe discharge-summary draft for clinician review."
    provenance: Optional[ProvenanceIndex] = None
    plan: list[PlanStep] = Field(default_factory=list)
    draft: DischargeSummaryDraft = Field(default_factory=DischargeSummaryDraft)
    flags: list[Flag] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)

    # control counters (the hard caps live here)
    step_count: int = 0
    replan_count: int = 0
    max_steps: int = 60
    finished: bool = False
    finish_reason: str = ""
    notes: list[str] = Field(default_factory=list)

    # free-form working data passed between stages (e.g. admission med list, raw section extractions)
    scratch: dict = Field(default_factory=dict)

    def add_flag(self, flag: Flag) -> None:
        self.flags.append(flag)

    def budget_exhausted(self, buffer: int = 3) -> bool:
        return self.step_count >= (self.max_steps - buffer)

    def next_plan_step(self) -> Optional[PlanStep]:
        for s in self.plan:
            if s.status == "pending":
                return s
        return None
