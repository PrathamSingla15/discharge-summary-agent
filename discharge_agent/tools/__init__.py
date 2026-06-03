"""Tools: registry + read/extract/reconcile/drug-interaction/escalate (all return ToolResult).

Every handler is `async def f(state: RunState, **kwargs) -> ToolResult` and NEVER raises
(failures become ToolResult.error_). The agent loop drives them through `execute_tool`,
which adds a hard timeout. See design.md §5.4 (tool suite) and §5.6 (reconciliation engines).
"""
from discharge_agent.tools.drug_interactions import drug_interaction_lookup
from discharge_agent.tools.escalate import escalate_flag
from discharge_agent.tools.extract import extract_section
from discharge_agent.tools.read_document import read_document
from discharge_agent.tools.reconcile_dates import reconcile_dates
from discharge_agent.tools.reconcile_dx import reconcile_diagnoses
from discharge_agent.tools.reconcile_meds import reconcile_medications
from discharge_agent.tools.reconcile_pending import reconcile_pending
from discharge_agent.tools.registry import TOOL_REGISTRY, execute_tool

__all__ = [
    "TOOL_REGISTRY", "execute_tool",
    "read_document", "extract_section",
    "reconcile_medications", "reconcile_diagnoses", "reconcile_pending", "reconcile_dates",
    "drug_interaction_lookup", "escalate_flag",
]
