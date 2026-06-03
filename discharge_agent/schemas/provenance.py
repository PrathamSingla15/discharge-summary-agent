"""Provenance index: the result of ingesting every page. The single source of truth the
agent reads from (NO retrieval/pruning — everything is available). Page/line keys let any
extracted value resolve back to a highlightable source location."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class LineStatus(str, Enum):
    ok = "ok"              # text read with reasonable confidence
    empty = "empty"        # region/page genuinely blank
    error = "error"        # read failed (timeout / exception) — NOT the same as empty
    illegible = "illegible"  # present but unreadable -> represented as [ILLEGIBLE], never guessed


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid")
    line_no: int
    text: str = ""
    status: LineStatus = LineStatus.ok
    confidence: Optional[float] = None


class PageRead(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str                          # best-effort logical document id
    page: int                            # 1-based page number in the PDF
    page_status: LineStatus = LineStatus.ok
    lines: list[Line] = Field(default_factory=list)
    raw_text: str = ""                   # full page text (joined)
    confidence: Optional[float] = None
    note: str = ""


class DocumentMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    doc_type: str = "unknown"            # admission_summary|discharge_summary|lab_report|drug_chart|nursing_note|consult|imaging|form|unknown
    pages: list[int] = Field(default_factory=list)
    title: str = ""


class ProvenanceIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patient_id: str = ""
    source_path: str = ""
    pages: list[PageRead] = Field(default_factory=list)
    documents: list[DocumentMeta] = Field(default_factory=list)

    # --- helpers used by extraction + the citation guardrail ---
    def get_page(self, page: int) -> Optional[PageRead]:
        for p in self.pages:
            if p.page == page:
                return p
        return None

    def span_text(self, page: int, line_start: int, line_end: int) -> str:
        """Concatenated text of [line_start, line_end] on `page` (for substring citation checks)."""
        p = self.get_page(page)
        if not p:
            return ""
        out = [ln.text for ln in p.lines if line_start <= ln.line_no <= line_end]
        return "\n".join(out) if out else p.raw_text

    def page_text(self, page: int) -> str:
        p = self.get_page(page)
        return p.raw_text if p else ""

    def all_text(self) -> str:
        return "\n\n".join(f"[doc={p.doc_id} page={p.page}]\n{p.raw_text}" for p in self.pages)

    def readable_pages(self) -> list[PageRead]:
        return [p for p in self.pages if p.page_status in (LineStatus.ok, LineStatus.illegible) and p.raw_text.strip()]
