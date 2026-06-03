"""Planner: produce the ordered, inspectable plan the loop executes (design §5.3 PLAN).

This is a genuine plan node (Plan-and-Solve): an LLM is *asked* to order the work,
but the plan is fully deterministic-by-default. The default plan covers exactly the
work Part 1 requires — extract each of the 10 sections, run the four reconciliation
engines, then check drug interactions — so the system runs end-to-end **without an
API key** (the planner falls back to the default on any LLM error). The LLM can only
reorder/annotate that scaffold; it can never drop a required step, because we
backfill any missing required step onto whatever the LLM returns.

Reconciliation is always scheduled (med/diagnosis/pending/date reconciliation must
always run). The agent's genuine discretion — *when* to call the drug-interaction
lookup and *when* to escalate — is exercised in the loop's REPLAN node, not here.
"""
from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from discharge_agent.agent.state import SECTIONS
from discharge_agent.contracts import ToolResult, ToolStatus
from discharge_agent.llm import LLMError, call_structured
from discharge_agent.promptbook import get_prompt
from discharge_agent.schemas import PlanStep, RunState

logger = logging.getLogger("discharge_agent.agent")

# The four deterministic reconciliation engines, scheduled after all sections are
# extracted (they diff/compare values that must already be in the draft/scratch).
_RECONCILE_ACTIONS = (
    "reconcile_medications",
    "reconcile_diagnoses",
    "reconcile_pending",
    "reconcile_dates",
)

# The planner system prompt, as a module constant so Part 2 can read/override it through the
# PromptBook (module-id "planner.system"). Default text is identical to the original inline prompt.
PLANNER_PROMPT = (
    "You are planning how an agent should draft a clinical discharge summary from a "
    "patient's scanned source documents. Produce an ORDERED plan as JSON.\n\n"
    "The plan MUST, in a sensible order:\n"
    f"  1. extract_section for EACH of these sections: {', '.join(SECTIONS)}\n"
    "  2. then run reconcile_medications, reconcile_diagnoses, reconcile_pending, reconcile_dates\n"
    "  3. then drug_interaction_lookup\n\n"
    "Use action='extract_section' with the matching 'section' for step 1; the other "
    "actions take no section. Do not invent other actions. Keep rationales short."
)


class _LLMPlanStep(BaseModel):
    """One step as proposed by the planner LLM (loose; validated/normalized below)."""
    action: str
    section: str = ""
    rationale: str = ""


class _LLMPlan(BaseModel):
    steps: list[_LLMPlanStep] = Field(default_factory=list)


def default_plan() -> list[PlanStep]:
    """The deterministic plan covering every Part-1 step (used as fallback & backfill).

    Order: extract all 10 required sections -> run the 4 reconciliation engines ->
    drug-interaction lookup. Escalation is decided dynamically in the loop, so it is
    intentionally not a fixed plan step.
    """
    steps: list[PlanStep] = []
    sid = 1
    for section in SECTIONS:
        steps.append(PlanStep(
            id=sid, action="extract_section", args={"section": section},
            rationale=f"Extract the '{section}' section from the source documents.",
        ))
        sid += 1
    for action in _RECONCILE_ACTIONS:
        steps.append(PlanStep(
            id=sid, action=action, args={},
            rationale=f"Run {action.replace('_', ' ')} to surface changes/conflicts.",
        ))
        sid += 1
    steps.append(PlanStep(
        id=sid, action="drug_interaction_lookup", args={},
        rationale="Check the assembled discharge medications for interactions (safety).",
    ))
    return steps


def _required_step_keys() -> set[tuple[str, str]]:
    """The (action, section) pairs every plan MUST contain, for backfill."""
    keys = {("extract_section", s) for s in SECTIONS}
    keys |= {(a, "") for a in _RECONCILE_ACTIONS}
    keys.add(("drug_interaction_lookup", ""))
    return keys


def _normalize_llm_plan(plan: _LLMPlan) -> list[PlanStep]:
    """Turn a validated LLM plan into PlanSteps, keeping only known actions and
    backfilling any required step the LLM omitted (so coverage is guaranteed)."""
    known = {"extract_section", *_RECONCILE_ACTIONS, "drug_interaction_lookup", "escalate_flag"}
    steps: list[PlanStep] = []
    seen: set[tuple[str, str]] = set()
    sid = 1
    for s in plan.steps:
        action = (s.action or "").strip()
        if action not in known:
            continue
        section = (s.section or "").strip() if action == "extract_section" else ""
        if action == "extract_section" and section not in SECTIONS:
            continue
        key = (action, section)
        if key in seen:
            continue
        seen.add(key)
        args = {"section": section} if action == "extract_section" else {}
        steps.append(PlanStep(id=sid, action=action, args=args, rationale=s.rationale))
        sid += 1

    # Backfill required steps the model dropped (no required work is ever lost).
    for action, section in sorted(_required_step_keys()):
        if (action, section) in seen:
            continue
        args = {"section": section} if action == "extract_section" else {}
        rationale = (f"Extract the '{section}' section (backfilled)."
                     if action == "extract_section"
                     else f"Run {action.replace('_', ' ')} (backfilled).")
        steps.append(PlanStep(id=sid, action=action, args=args, rationale=rationale))
        sid += 1
    return steps


async def make_initial_plan(state: RunState) -> list[PlanStep]:
    """Produce the ordered plan. Tries the LLM; falls back to the default on ANY error.

    Coverage of all required steps is guaranteed either way (LLM output is
    backfilled; the fallback is complete by construction).
    """
    prompt = get_prompt("planner.system", PLANNER_PROMPT)
    try:
        plan = await call_structured(prompt, _LLMPlan)
        steps = _normalize_llm_plan(plan)
        if steps:
            logger.info("[PLAN] LLM plan accepted (%d steps after normalization)", len(steps))
            return steps
        logger.warning("[PLAN] LLM plan empty after normalization; using default plan")
    except LLMError as e:
        logger.info("[PLAN] no LLM plan (%s); using deterministic default plan", e)
    except Exception as e:  # planner must never break the run
        logger.warning("[PLAN] planner error (%s); using deterministic default plan", e)
    return default_plan()


def should_escalate(result: ToolResult) -> bool:
    """True if a tool result warrants an explicit escalate_flag call.

    Conflicts always warrant escalation. A drug-interaction lookup that returned
    interactions (signalled via result.meta['interactions']) is a safety trigger.
    """
    if result.status == ToolStatus.conflict:
        return True
    if result.status == ToolStatus.ok and result.meta.get("interactions"):
        return True
    return False
