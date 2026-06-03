"""Deterministic citation check (guardrail stack item 2; design.md §5.5/2).

The cheapest and strongest anti-fabrication gate, no LLM involved: for every value the agent
marked `sourced`, each evidence `quote` must actually appear (case- and whitespace-insensitive) in
the cited provenance span — or, failing that, anywhere on the cited page. If a quote cannot be
located, the evidence is mis-attributed (or hallucinated), so we DOWNGRADE the value to `pending`
(never delete it) and raise an `unverified` flag for clinician review.

This catches the classic fabrication failure mode where the model emits a plausible value and an
evidence pointer that does not support it.
"""
from __future__ import annotations

import re

from discharge_agent.schemas import (
    Evidence,
    FieldStatus,
    Flag,
    RunState,
)

from discharge_agent.guardrails._common import add_flag, iter_clinical_values

_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    """Lowercase and collapse all runs of whitespace to a single space for tolerant matching."""
    return _WS_RE.sub(" ", (text or "").lower()).strip()


def _quote_supported(state: RunState, ev: Evidence) -> bool:
    """True iff the evidence quote is found in the cited span or page text (normalized substring)."""
    quote = _norm(ev.quote)
    if not quote:
        # A sourced value whose evidence carries no quote text cannot be verified -> treat as unsupported.
        return False
    if state.provenance is None:
        # No index to check against; cannot confirm -> unsupported (fail safe, downgrade).
        return False
    span = _norm(state.provenance.span_text(ev.page, ev.line_start, ev.line_end))
    if span and quote in span:
        return True
    page = _norm(state.provenance.page_text(ev.page))
    return bool(page) and quote in page


def citation_check(state: RunState) -> RunState:
    """Downgrade every `sourced` value whose evidence cannot be located in the source. In place."""
    for cv in iter_clinical_values(state.draft):
        if cv.status != FieldStatus.sourced:
            continue
        # Every evidence span must be locatable; one unverifiable quote condemns the value.
        if cv.evidence and all(_quote_supported(state, ev) for ev in cv.evidence):
            continue

        cv.status = FieldStatus.pending
        cv.review_flag = "unverified"
        add_flag(
            state,
            Flag(
                severity="moderate",
                category="unverified",
                message=(
                    f"Could not verify cited evidence for '{cv.field}'"
                    + (f" (value: {cv.value!r})" if cv.value else "")
                    + "; downgraded to pending for clinician review."
                ),
                field=cv.field,
                evidence=list(cv.evidence),
            ),
        )
    return state
