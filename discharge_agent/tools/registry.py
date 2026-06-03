"""Tool registry + execute_tool: the single entry point the agent loop calls.

`execute_tool` runs the named handler under a hard timeout and converts EVERY failure
mode into a ToolResult.error_ (unknown name, timeout, or any exception). No tool call
can ever raise to the loop or hang it — this is the structural half of Req 8 (robust
failure handling) and Req 9 (control).
"""
from __future__ import annotations

import asyncio
import logging

from discharge_agent.config import settings
from discharge_agent.contracts import ToolResult
from discharge_agent.schemas import RunState
from discharge_agent.tools.drug_interactions import drug_interaction_lookup
from discharge_agent.tools.escalate import escalate_flag
from discharge_agent.tools.extract import extract_section
from discharge_agent.tools.read_document import read_document
from discharge_agent.tools.reconcile_dates import reconcile_dates
from discharge_agent.tools.reconcile_dx import reconcile_diagnoses
from discharge_agent.tools.reconcile_meds import reconcile_medications
from discharge_agent.tools.reconcile_pending import reconcile_pending

logger = logging.getLogger("discharge_agent.tools")

# name -> async handler(state, **kwargs) -> ToolResult
TOOL_REGISTRY: dict[str, callable] = {
    "read_document": read_document,
    "extract_section": extract_section,
    "reconcile_medications": reconcile_medications,
    "reconcile_diagnoses": reconcile_diagnoses,
    "reconcile_pending": reconcile_pending,
    "reconcile_dates": reconcile_dates,
    "drug_interaction_lookup": drug_interaction_lookup,
    "escalate_flag": escalate_flag,
}


async def execute_tool(name: str, state: RunState, **kwargs) -> ToolResult:
    """Run a registered tool under settings.tool_timeout_s. Always returns a ToolResult.

    - unknown tool name        -> error_
    - timeout                  -> error_ (the handler is cancelled)
    - any exception inside it   -> error_ (handlers also guard themselves; this is defense in depth)
    """
    handler = TOOL_REGISTRY.get(name)
    if handler is None:
        logger.warning("[TOOL] unknown tool requested: %s", name)
        return ToolResult.error_(message=f"unknown tool '{name}'", tool=name)

    try:
        result = await asyncio.wait_for(handler(state, **kwargs), timeout=settings.tool_timeout_s)
        if not isinstance(result, ToolResult):  # a handler must return a ToolResult
            return ToolResult.error_(message=f"tool '{name}' returned {type(result).__name__}, not ToolResult",
                                     tool=name)
        return result
    except asyncio.TimeoutError:
        logger.warning("[TOOL] %s timed out after %ss", name, settings.tool_timeout_s)
        return ToolResult.error_(message=f"tool '{name}' timed out after {settings.tool_timeout_s}s", tool=name)
    except Exception as e:  # never let a tool crash the loop
        logger.exception("[TOOL] %s raised", name)
        return ToolResult.error_(message=f"tool '{name}' raised: {e}", tool=name)
