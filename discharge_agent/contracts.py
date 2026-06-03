"""Shared execution contracts so all modules (and parallel teammates) build against stable types.

- Every tool returns a ToolResult with a discrete `status` (ok|empty|conflict|error). The agent
  loop's REPLAN node branches on this status — that is what makes failure/empty/conflict handling
  explicit rather than inferred from prose.
- `empty` (genuinely absent in source) and `error` (the call failed) are DISTINCT, so a failed
  call is never mistaken for "field absent".
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from discharge_agent.schemas import Evidence, RunState


class ToolStatus(str, Enum):
    ok = "ok"
    empty = "empty"
    conflict = "conflict"
    error = "error"


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    status: ToolStatus
    data: Any = None                                   # tool-specific payload (often ClinicalValue(s) / dict)
    evidence: list[Evidence] = Field(default_factory=list)
    message: str = ""                                  # human-readable note (esp. on empty/error)
    meta: dict = Field(default_factory=dict)

    # --- convenience constructors ---
    @classmethod
    def ok_(cls, data: Any = None, evidence: list[Evidence] | None = None, **meta: Any) -> "ToolResult":
        return cls(status=ToolStatus.ok, data=data, evidence=evidence or [], meta=meta)

    @classmethod
    def empty_(cls, message: str = "", **meta: Any) -> "ToolResult":
        return cls(status=ToolStatus.empty, message=message, meta=meta)

    @classmethod
    def conflict_(cls, data: Any = None, evidence: list[Evidence] | None = None, message: str = "", **meta: Any) -> "ToolResult":
        return cls(status=ToolStatus.conflict, data=data, evidence=evidence or [], message=message, meta=meta)

    @classmethod
    def error_(cls, message: str = "", **meta: Any) -> "ToolResult":
        return cls(status=ToolStatus.error, message=message, meta=meta)


@runtime_checkable
class ToolHandler(Protocol):
    """All tool handlers are async and return a ToolResult. They must NEVER raise to the caller
    (catch internally and return ToolResult.error_)."""
    async def __call__(self, state: RunState, **kwargs: Any) -> ToolResult: ...


@runtime_checkable
class Guardrail(Protocol):
    """A guardrail inspects/annotates RunState (adds flags, downgrades unverifiable values, etc.)
    and returns the (mutated) RunState. May be sync or async; the loop awaits if a coroutine is returned."""
    def __call__(self, state: RunState) -> RunState: ...
