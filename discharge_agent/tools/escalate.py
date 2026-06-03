"""escalate_flag: the agent's 'flag for clinician review' action (Req 7).

A safety concern is surfaced by appending a Flag to RunState — the do-not-bury
surface that the flags renderer emits. This is a mocked escalation: in production
it would page a clinician / open a review ticket.
"""
from __future__ import annotations

from discharge_agent.contracts import ToolResult
from discharge_agent.schemas import Flag, RunState
from discharge_agent.tools._common import coerce_evidence, log


async def escalate_flag(state: RunState, message: str = "", severity: str = "high",
                        category: str = "safety", field: str = "",
                        evidence: list | None = None, **_: object) -> ToolResult:
    """Append a clinician-review Flag and echo it back. Never raises."""
    try:
        sev = severity if severity in {"info", "low", "moderate", "high", "critical"} else "high"
        # accept pre-built Evidence objects or loose dicts; don't drop a caller's citation
        # just because the quote can't be re-located (require_quote=False).
        evs = coerce_evidence(state.provenance, evidence, require_quote=False) if evidence else []
        flag = Flag(severity=sev, category=category or "safety", message=message, field=field, evidence=evs)
        state.add_flag(flag)
        log("escalate_flag severity=%s category=%s field=%s", sev, category, field)
        return ToolResult.ok_(data=message, evidence=evs, escalated=True, severity=sev, category=category)
    except Exception as e:  # never raise to the loop
        return ToolResult.error_(message=f"escalate_flag failed: {e}")
