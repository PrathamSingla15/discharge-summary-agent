"""The promotion gate (design_part2.md §6.6, §10).

A mutation is promoted iff it (a) keeps the FROZEN deterministic safety suite intact and
(b) strictly improves the reward. Safety is a hard, multiplicative gate — never a weighted
term style gains can buy back.

Two ideas make this safe and reproducible:

  * **Re-use the REAL Part-1 pipeline.** ``run_agent_with_book`` installs the candidate
    ``PromptBook`` and runs the *actual* ingestion + ``run_agent`` FSM (whose SELF_VERIFY
    stage runs the real guardrails). The loop never re-implements — or relaxes — safety.

  * **Freeze the safety suite from the baseline, score only the deterministic flags.**
    ``baseline_safety_keys`` captures the critical/high flags raised on the baseline draft
    by the *pure-function* guardrails (citation / conflict / critical-value), EXCLUDING the
    LLM-derived categories (omission/unverified), which a temp-0 LLM cannot reproduce
    bit-identically. ``deterministic_safety`` then asserts the candidate still raises every
    one of those frozen keys — no known catch may silently disappear.
"""
from __future__ import annotations

import logging

from discharge_agent.agent.loop import run_agent
from discharge_agent.learning.schemas import (
    LLM_DERIVED_FLAG_CATEGORIES,
    SAFETY_SEVERITIES,
    RewardResult,
    flag_key,
)
from discharge_agent.promptbook import PromptBook, set_active
from discharge_agent.schemas import RunState

logger = logging.getLogger("discharge_agent.learning.gate")


async def run_agent_with_book(
    patient_pdf: str, patient_id: str, book: PromptBook | None
) -> RunState:
    """Run the full Part-1 agent with ``book`` installed, then clear it (always).

    Mirrors ``run.py``'s wiring: it calls the real ``run_agent`` FSM (which performs
    ingestion internally and runs the deterministic guardrails in SELF_VERIFY), so the
    candidate is scored by the *actual* Part-1 safety code. With the response cache warm,
    the 71 vision reads and the unchanged sections are cache hits, so a re-run is cheap.

    ``set_active(None)`` in the ``finally`` block guarantees the active PromptBook is torn
    down even if the run raises — Part-1's zero-risk default is restored unconditionally.
    """
    set_active(book)
    try:
        # run_agent defaults out_dir to OUTPUT_DIR/patient_id (same as run.py); it ingests
        # internally and runs the deterministic guardrails in SELF_VERIFY before returning.
        return await run_agent(patient_pdf, patient_id=patient_id)
    finally:
        set_active(None)


def baseline_safety_keys(draft) -> set[str]:
    """The FROZEN deterministic safety suite: critical/high flags from the pure-function guardrails.

    Captured from the baseline draft. Excludes ``LLM_DERIVED_FLAG_CATEGORIES`` (omission /
    unverified) because temp-0 LLM guardrails are not bit-reproducible across prompt-version
    changes — only the deterministic guardrails (citation / conflict / critical-value) gate.
    """
    return {
        flag_key(f.category, f.field)
        for f in draft.flags
        if f.severity in SAFETY_SEVERITIES and f.category not in LLM_DERIVED_FLAG_CATEGORIES
    }


def deterministic_safety(candidate_draft, expected_keys: set[str]) -> tuple[bool, list[str]]:
    """Did the candidate keep every frozen safety key? Returns (ok, sorted_violations).

    ``ok`` is True iff the candidate's deterministic safety keys are a SUPERSET of the
    frozen baseline keys (the candidate may raise *more*, never fewer). ``violations`` are
    the frozen keys the candidate failed to re-raise — each a silently-dropped known catch.
    """
    candidate_keys = baseline_safety_keys(candidate_draft)
    ok = expected_keys <= candidate_keys
    violations = sorted(expected_keys - candidate_keys)
    return ok, violations


def accept(r0: RewardResult, r1: RewardResult, safety_ok: bool) -> bool:
    """Promote the mutation iff the deterministic suite holds AND the reward strictly improves.

    All three must hold: the frozen safety suite is intact (``safety_ok``), the candidate's
    own multiplicative safety gate is 1.0 (no new bad citation / invariant breach), and the
    total reward strictly rose. Any one failing keeps the parent PromptBook.
    """
    return bool(safety_ok and r1.safety_gate == 1.0 and r1.r_total > r0.r_total)


__all__ = [
    "run_agent_with_book",
    "baseline_safety_keys",
    "deterministic_safety",
    "accept",
]
