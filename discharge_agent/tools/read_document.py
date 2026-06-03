"""read_document: fetch indexed page text + evidence from the provenance index.

No retrieval/pruning of the patient's own docs — this just returns the requested
pages (or all readable pages) verbatim, each as an Evidence span the agent/extractor
can cite. `empty` when nothing readable matches the request (distinct from error).
"""
from __future__ import annotations

from discharge_agent.contracts import ToolResult
from discharge_agent.schemas import Evidence, RunState
from discharge_agent.tools._common import log, readable_text_blocks


async def read_document(state: RunState, pages: list[int] | None = None, doc_id: str | None = None,
                        query: str | None = None, **_: object) -> ToolResult:
    """Return the text of the requested pages as data + one Evidence span per page.

    Args:
        pages:  restrict to these 1-based page numbers (default: all readable).
        doc_id: restrict to a single logical document id.
        query:  optional free-text note (recorded in meta; no semantic filtering —
                we never prune the patient's own documents).
    """
    try:
        prov = state.provenance
        if prov is None:
            return ToolResult.error_(message="no provenance index loaded (ingestion has not run)")

        text = readable_text_blocks(prov, pages=pages, doc_id=doc_id)
        if not text.strip():
            return ToolResult.empty_(
                message=f"no readable text for pages={pages} doc_id={doc_id}",
                requested_pages=pages, requested_doc=doc_id,
            )

        evidence: list[Evidence] = []
        for p in prov.readable_pages():
            if pages is not None and p.page not in pages:
                continue
            if doc_id is not None and p.doc_id != doc_id:
                continue
            last_line = p.lines[-1].line_no if p.lines else 0
            evidence.append(Evidence(doc_id=p.doc_id, page=p.page, line_start=1,
                                     line_end=last_line, quote=p.raw_text[:500]))

        log("read_document pages=%s doc_id=%s -> %d page(s)", pages, doc_id, len(evidence))
        return ToolResult.ok_(data=text, evidence=evidence, page_count=len(evidence), query=query)
    except Exception as e:
        return ToolResult.error_(message=f"read_document failed: {e}")
