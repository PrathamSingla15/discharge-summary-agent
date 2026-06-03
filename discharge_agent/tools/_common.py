"""Shared helpers for the tool suite (logging + provenance/evidence utilities).

Kept deliberately small. Tools import from here so evidence construction and the
`[TOOL]` log prefix are consistent across the suite.
"""
from __future__ import annotations

import logging
import re

from discharge_agent.schemas import Evidence, ProvenanceIndex

logger = logging.getLogger("discharge_agent.tools")


def log(msg: str, *args) -> None:
    """`[TOOL]`-prefixed info log (mirrors the project's [COMPONENT] convention)."""
    logger.info("[TOOL] " + msg, *args)


def readable_text_blocks(prov: ProvenanceIndex | None, pages: list[int] | None = None,
                         doc_id: str | None = None) -> str:
    """Render the (optionally filtered) provenance as one prompt-ready string.

    Each page is wrapped with a `[doc=<id> page=<n>]` header and its lines are
    numbered (`<line_no>| text`) so an LLM can cite exact doc/page/line spans.
    Only readable pages (ok/illegible with non-blank text) are included.
    """
    if prov is None:
        return ""
    out: list[str] = []
    for p in prov.readable_pages():
        if pages is not None and p.page not in pages:
            continue
        if doc_id is not None and p.doc_id != doc_id:
            continue
        numbered = "\n".join(f"{ln.line_no}| {ln.text}" for ln in p.lines if ln.text.strip())
        body = numbered if numbered.strip() else p.raw_text
        out.append(f"[doc={p.doc_id} page={p.page}]\n{body}")
    return "\n\n".join(out)


def _norm(s: str) -> str:
    """Whitespace-collapsed, lowercased form for tolerant substring checks."""
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def verify_quote(prov: ProvenanceIndex | None, ev: Evidence) -> bool:
    """True iff the evidence quote is found at (or on) the cited page/span.

    Tolerant to whitespace/case differences introduced by OCR rendering. This is
    a sanity check used when accepting model-supplied evidence — the dedicated
    citation guardrail performs the authoritative verification.
    """
    if prov is None or not ev.quote.strip():
        return False
    q = _norm(ev.quote)
    span = _norm(prov.span_text(ev.page, ev.line_start, ev.line_end))
    if q and q in span:
        return True
    # fall back to the whole page (line numbers from the model may be off-by-a-bit)
    return bool(q and q in _norm(prov.page_text(ev.page)))


def coerce_evidence(prov: ProvenanceIndex | None, items, *, require_quote: bool = True) -> list[Evidence]:
    """Turn loosely-typed evidence dicts/objects into validated Evidence.

    Keeps only spans whose quote can be located in the provenance (when
    `require_quote`), so we never attach an unverifiable citation to a value.
    """
    out: list[Evidence] = []
    for it in items or []:
        try:
            if isinstance(it, Evidence):
                ev = it
            elif isinstance(it, dict):
                ev = Evidence(
                    doc_id=str(it.get("doc_id", "")),
                    page=int(it.get("page", 0) or 0),
                    line_start=int(it.get("line_start", 0) or 0),
                    line_end=int(it.get("line_end", it.get("line_start", 0)) or 0),
                    quote=str(it.get("quote", "")),
                )
            else:
                continue
        except (TypeError, ValueError):
            continue
        if require_quote and not verify_quote(prov, ev):
            continue
        out.append(ev)
    return out
