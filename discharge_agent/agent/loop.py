"""The agent loop: a deterministic finite-state machine (design §5.3).

    INGEST -> PLAN -> (EXECUTE_STEP -> REPLAN)* -> SELF_VERIFY -> FINALIZE

Design principles made concrete here:
  * **Deterministic control flow, probabilistic LLM.** Every transition below is
    plain code we own; the LLM is confined to tool internals (extract/verify) and
    the (always-backfilled) planner. The REPLAN node branches on the *discrete*
    ``ToolResult.status`` — never on free-form model prose.
  * **Never crash; never treat a failed call as success.** Every tool call is
    wrapped so an exception becomes a ToolResult.error_, and the ``error`` branch
    retries (capped) then records an ``extraction_failed`` flag — it is never
    promoted to ``ok``.
  * **Hard step cap with graceful finalize (Req 9).** ``state.step_count`` counts
    tool/LLM calls; at ``max_steps - step_buffer`` the loop short-circuits to
    SELF_VERIFY, emitting the *partial* draft with a ``budget`` flag.
  * **Full trace (Req 10).** Every iteration appends one TraceEvent
    (reasoning -> action -> inputs -> result -> next_state) via the TraceWriter.

The loop calls tools ONLY through ``execute_tool`` and guardrails directly; it never
imports a specific tool implementation.
"""
from __future__ import annotations

import logging
from pathlib import Path

from discharge_agent.agent.planner import make_initial_plan, should_escalate
from discharge_agent.agent.state import apply_section, assemble_summary
from discharge_agent.config import OUTPUT_DIR, settings
from discharge_agent.contracts import ToolResult, ToolStatus
from discharge_agent.guardrails import (
    anti_omission_sweep,
    citation_check,
    conflict_detection,
    critical_value_detector,
    entailment_gate,
)
from discharge_agent.ingestion import build_provenance_index
from discharge_agent.schemas import (
    DischargeSummaryDraft,
    Evidence,
    Flag,
    PlanStep,
    RunState,
    TraceEvent,
)
from discharge_agent.trace.writer import TraceWriter

logger = logging.getLogger("discharge_agent.agent")


def _evidence_refs(result: ToolResult) -> list[dict]:
    """Compact evidence pointers for the trace (doc/page/lines, no full quotes)."""
    refs: list[dict] = []
    for e in result.evidence:
        if isinstance(e, Evidence):
            refs.append({"doc_id": e.doc_id, "page": e.page,
                         "line_start": e.line_start, "line_end": e.line_end})
    return refs


def _result_summary(result: ToolResult) -> str:
    """A short human-readable description of a tool result for the trace."""
    if result.message:
        return result.message[:200]
    data = result.data
    if data is None:
        return f"status={result.status.value}"
    if isinstance(data, (list, tuple)):
        return f"{result.status.value}: {len(data)} item(s)"
    if isinstance(data, dict):
        return f"{result.status.value}: keys={list(data.keys())[:6]}"
    return f"{result.status.value}: {str(data)[:120]}"


async def _safe_execute(state: RunState, action: str, **kwargs) -> ToolResult:
    """Call execute_tool, converting any escape of an exception into ToolResult.error_.

    Tools are contracted never to raise, but this is the loop's own safety net so a
    misbehaving tool can never crash the run (Req 8).
    """
    from discharge_agent.tools import execute_tool  # imported lazily (parallel module)
    try:
        result = await execute_tool(action, state, **kwargs)
        if not isinstance(result, ToolResult):  # defensive: enforce the contract
            return ToolResult.error_(message=f"{action} returned non-ToolResult {type(result).__name__}")
        return result
    except Exception as e:  # the net: an error is an error, never a success
        logger.warning("[LOOP] tool '%s' raised: %s", action, e)
        return ToolResult.error_(message=f"{action} raised {type(e).__name__}: {e}")


async def _run_guardrail(name: str, fn, state: RunState) -> RunState:
    """Run one guardrail (sync or async); on failure record a flag and keep going.

    Self-verify is bounded and best-effort: one guardrail failing must not abort the
    others or the finalize (design §5.3 — each guarded).
    """
    try:
        result = fn(state)
        if hasattr(result, "__await__"):
            result = await result
        return result if isinstance(result, RunState) else state
    except Exception as e:
        logger.warning("[LOOP] guardrail '%s' failed: %s", name, e)
        state.add_flag(Flag(severity="low", category="verification",
                            message=f"guardrail '{name}' did not complete: {e}"))
        return state


def _apply_replan(state: RunState, step: PlanStep, result: ToolResult) -> str:
    """REPLAN: branch on the discrete tool status and mutate state accordingly.

    Returns the next state label for the trace. This is the single place that turns
    a tool's status into draft/flag/conflict writes — the 'real re-plan' node.
    """
    action = step.action
    section = step.args.get("section", "")

    if result.status == ToolStatus.ok:
        # Extraction results are mapped into the draft; reconcile/DDI tools already
        # mutated state (flags/conflicts/medication_changes) inside the tool.
        if action == "extract_section":
            apply_section(state, section, result.data)
        step.status = "done"
        return "EXECUTE_STEP"

    if result.status == ToolStatus.empty:
        # Genuinely absent in the source -> the draft already holds `missing`
        # defaults. Record it so the gap is observable; never infer a value.
        step.status = "done"
        if action == "extract_section":
            state.add_flag(Flag(severity="low", category="missing", field=section,
                                message=f"'{section}' not found in source documents: {result.message}".strip()))
        return "EXECUTE_STEP"

    if result.status == ToolStatus.conflict:
        # The tool recorded the conflict (both values + sources). Ensure it is on
        # state and escalate it — conflicts are surfaced, never resolved.
        if action == "extract_section" and result.data is not None:
            apply_section(state, section, result.data)
        step.status = "done"
        return "REPLAN"  # escalation handled by the caller via should_escalate

    # result.status == error  -> retry (capped), then mark failed + flag.
    return "RETRY"


async def _execute_step(state: RunState, step: PlanStep, trace: TraceWriter) -> None:
    """Execute one plan step with capped retries; log the trace; apply REPLAN.

    The whole step (including each retry attempt) is wrapped so nothing can escape:
    every attempt counts against the step budget and is logged.
    """
    attempts = 0
    result = ToolResult.error_(message="not executed")
    while True:
        attempts += 1
        state.step_count += 1
        result = await _safe_execute(state, step.action, **step.args)

        next_state = _apply_replan(state, step, result)

        trace.log(TraceEvent(
            step_idx=state.step_count,
            state="EXECUTE",
            reasoning=step.rationale or f"Execute planned step '{step.action}'.",
            action=step.action,
            tool=step.action,
            inputs=dict(step.args),
            result_status=result.status.value,
            result_summary=_result_summary(result),
            evidence_refs=_evidence_refs(result),
            next_state="SELF_VERIFY" if state.budget_exhausted(settings.step_buffer) else next_state,
        ))

        if next_state == "RETRY":
            if attempts <= settings.max_step_retries and not state.budget_exhausted(settings.step_buffer):
                state.replan_count += 1
                logger.info("[LOOP] retrying '%s' (attempt %d/%d)",
                            step.action, attempts, settings.max_step_retries + 1)
                continue
            # Out of retries (or out of budget): record the failure as a flag and
            # mark the step failed. A failed call is NEVER treated as success.
            step.status = "failed"
            state.add_flag(Flag(severity="moderate", category="extraction_failed",
                                field=step.args.get("section", ""),
                                message=f"step '{step.action}' failed after {attempts} attempt(s): {result.message}"))
            return

        if next_state == "REPLAN" and should_escalate(result):
            await _escalate_from_result(state, step, result, trace)
        return

    # unreachable


async def _escalate_from_result(state: RunState, step: PlanStep, result: ToolResult,
                                trace: TraceWriter) -> None:
    """Agent-decided escalation: a conflict/interaction result -> escalate_flag tool.

    This is where the agent *decides when* to use the escalation tool (Req 7): it is
    driven by the tool status, not scheduled in the plan.
    """
    state.step_count += 1
    msg = result.message or f"{step.action} surfaced an issue requiring review"
    category = "interaction" if result.meta.get("interactions") else "conflict"
    severity = "high"
    esc = await _safe_execute(
        state, "escalate_flag",
        message=msg, severity=severity, category=category,
        field=step.args.get("section", ""), evidence=list(result.evidence),
    )
    trace.log(TraceEvent(
        step_idx=state.step_count,
        state="REPLAN",
        reasoning=f"'{step.action}' returned {result.status.value}; escalating for clinician review.",
        action="escalate_flag",
        tool="escalate_flag",
        inputs={"category": category, "severity": severity},
        result_status=esc.status.value,
        result_summary=_result_summary(esc),
        next_state="EXECUTE_STEP",
    ))


async def _self_verify(state: RunState, trace: TraceWriter) -> RunState:
    """SELF_VERIFY (bounded): run the guardrail stack, each guarded independently.

    Order mirrors design §5.3.5: citation substring check -> entailment gate ->
    conflict detection -> critical-value detector -> anti-omission sweep.
    """
    guardrails = [
        ("citation_check", citation_check),
        ("entailment_gate", entailment_gate),
        ("conflict_detection", conflict_detection),
        ("critical_value_detector", critical_value_detector),
        ("anti_omission_sweep", anti_omission_sweep),
    ]
    for name, fn in guardrails:
        state.step_count += 1
        before_flags = len(state.flags)
        state = await _run_guardrail(name, fn, state)
        trace.log(TraceEvent(
            step_idx=state.step_count,
            state="SELF_VERIFY",
            reasoning=f"Run guardrail '{name}' over the assembled draft.",
            action=name,
            tool=name,
            inputs={},
            result_status="ok",
            result_summary=f"flags now {len(state.flags)} (+{len(state.flags) - before_flags})",
            next_state="FINALIZE" if name == "anti_omission_sweep" else "SELF_VERIFY",
        ))
    return state


async def run_agent(pdf_path: str, patient_id: str = "", out_dir: str | Path | None = None) -> RunState:
    """Run the full agent FSM for one patient and return the final RunState.

    Always returns a finalized state (``finished=True``): ingestion failure, tool
    failure, or the step cap all degrade gracefully to a partial draft with flags —
    the loop never raises to the caller.
    """
    pid = patient_id or Path(pdf_path).stem
    run_out = Path(out_dir) if out_dir else (OUTPUT_DIR / pid)
    run_out.mkdir(parents=True, exist_ok=True)
    trace = TraceWriter(run_out / "trace.jsonl")

    state = RunState(patient_id=pid, source_path=str(pdf_path), max_steps=settings.max_steps)
    state.draft = DischargeSummaryDraft.empty(pid)

    # ---------------------------------------------------------------- INGEST
    try:
        state.provenance = await build_provenance_index(
            pdf_path, patient_id=pid, dpi=settings.raster_dpi,
        )
        n_pages = len(state.provenance.pages) if state.provenance else 0
        trace.log(TraceEvent(
            step_idx=0, state="INGEST",
            reasoning="Rasterize and vision-read every source page into a provenance index.",
            action="build_provenance_index", tool="ingestion",
            inputs={"pdf_path": str(pdf_path), "patient_id": pid},
            result_status="ok", result_summary=f"indexed {n_pages} page(s)",
            next_state="PLAN",
        ))
    except Exception as e:
        # Ingestion failure is reported and the run finalizes gracefully (empty draft
        # + flag), rather than crashing — robustness (Req 8).
        logger.warning("[LOOP] ingestion failed: %s", e)
        state.add_flag(Flag(severity="critical", category="extraction_failed",
                            message=f"ingestion failed; no source could be read: {e}"))
        trace.log(TraceEvent(
            step_idx=0, state="INGEST",
            reasoning="Attempt to ingest the source PDF.",
            action="build_provenance_index", tool="ingestion",
            inputs={"pdf_path": str(pdf_path)},
            result_status="error", result_summary=str(e)[:200],
            next_state="FINALIZE",
        ))
        return _finalize(state, trace, run_out, reason="ingestion_failed")

    # ---------------------------------------------------------------- PLAN
    try:
        state.plan = await make_initial_plan(state)
    except Exception as e:  # planner is already defensive, but keep the run alive
        logger.warning("[LOOP] planning failed: %s", e)
        from discharge_agent.agent.planner import default_plan
        state.plan = default_plan()
        state.add_flag(Flag(severity="low", category="info",
                            message=f"planner fell back to default plan: {e}"))
    trace.log(TraceEvent(
        step_idx=state.step_count, state="PLAN",
        reasoning="Produce an ordered, inspectable plan covering all required sections, "
                  "reconciliation engines, and the interaction check.",
        action="make_initial_plan", tool="planner",
        inputs={"steps": [{"action": s.action, **({"section": s.args.get("section")} if s.args.get("section") else {})}
                          for s in state.plan]},
        result_status="ok", result_summary=f"{len(state.plan)} planned step(s)",
        next_state="EXECUTE_STEP",
    ))

    # ---------------------------------------------------- EXECUTE_STEP / REPLAN loop
    while True:
        if state.budget_exhausted(settings.step_buffer):
            # Graceful degradation: stop taking new steps, finalize the partial draft.
            state.add_flag(Flag(severity="moderate", category="budget",
                                message=f"step budget reached ({state.step_count}/{state.max_steps}); "
                                        "finalizing partial draft. Unfinished items remain missing/pending."))
            logger.info("[LOOP] budget reached at step %d; finalizing", state.step_count)
            break
        step = state.next_plan_step()
        if step is None:
            break  # plan complete
        await _execute_step(state, step, trace)

    # ---------------------------------------------------------------- SELF_VERIFY
    state = await _self_verify(state, trace)

    # ---------------------------------------------------------------- FINALIZE
    reason = "budget" if any(f.category == "budget" for f in state.flags) else "plan_complete"
    return _finalize(state, trace, run_out, reason=reason)


def _finalize(state: RunState, trace: TraceWriter, run_out: Path, reason: str) -> RunState:
    """FINALIZE: assemble the draft, stamp the finish reason, log the terminal event."""
    assemble_summary(state)
    state.finished = True
    state.finish_reason = reason
    trace.log(TraceEvent(
        step_idx=state.step_count, state="FINALIZE",
        reasoning="Assemble the final draft with all flags and conflicts surfaced.",
        action="assemble_summary", tool="output",
        inputs={"reason": reason},
        result_status="ok",
        result_summary=f"{len(state.draft.flags)} flag(s), {len(state.draft.conflicts)} conflict(s)",
        next_state="DONE",
    ))
    logger.info("[LOOP] finalized (%s): %d flags, %d conflicts",
                reason, len(state.draft.flags), len(state.draft.conflicts))
    return state
