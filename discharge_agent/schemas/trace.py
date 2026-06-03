"""TraceEvent: one observable step in the agent loop (reasoning -> action -> inputs -> result -> next)."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_idx: int
    state: str                    # INGEST | PLAN | EXECUTE | REPLAN | SELF_VERIFY | FINALIZE
    reasoning: str = ""
    action: str = ""              # tool / action chosen
    tool: str = ""
    inputs: dict = Field(default_factory=dict)
    result_status: str = ""       # ok | empty | conflict | error | ...
    result_summary: str = ""
    evidence_refs: list[dict] = Field(default_factory=list)
    next_state: str = ""
    ts: str = ""                  # ISO-8601 timestamp, stamped by the trace writer at runtime
