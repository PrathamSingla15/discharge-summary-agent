"""Build the :class:`ProvenanceIndex` — ingest *every* page of the source PDF.

Pipeline (design §5.1): rasterize all pages -> vision-read them concurrently (bounded by a
semaphore) -> assemble a provenance index the agent reads from directly. There is NO
retrieval/pruning of the patient's own documents: full ingestion, per-page provenance.

The per-call response cache in :func:`call_vision` makes re-runs cheap and replayable, so
re-ingesting the same PDF is effectively free after the first pass.
"""
from __future__ import annotations

import asyncio
import logging

from discharge_agent.config import settings
from discharge_agent.ingestion.rasterize import rasterize_pdf
from discharge_agent.ingestion.vision import read_page
from discharge_agent.schemas import DocumentMeta, LineStatus, PageRead, ProvenanceIndex

logger = logging.getLogger(__name__)


def _doc_type_of(page: PageRead) -> str:
    """Pull the detected doc_type back out of the page note (set by read_page)."""
    if page.note.startswith("doc_type="):
        return page.note.split("=", 1)[1].strip() or "unknown"
    return "unknown"


def _group_documents(pages: list[PageRead]) -> list[DocumentMeta]:
    """Best-effort grouping of consecutive pages sharing a doc_type into logical documents.

    Per the spec this is optional metadata (per-page provenance is authoritative); imperfect
    grouping is acceptable, so we keep it simple: a run of adjacent pages with the same
    detected doc_type becomes one DocumentMeta. Blank/failed pages don't break a run but are
    recorded under their own type so they remain visible.
    """
    documents: list[DocumentMeta] = []
    current: DocumentMeta | None = None
    for page in pages:
        dtype = _doc_type_of(page)
        if current is not None and current.doc_type == dtype:
            current.pages.append(page.page)
        else:
            current = DocumentMeta(doc_id=f"doc{len(documents) + 1}", doc_type=dtype, pages=[page.page])
            documents.append(current)
    return documents


async def build_provenance_index(
    pdf_path: str,
    patient_id: str = "",
    dpi: int = settings.raster_dpi,
    max_pages: int | None = None,
    concurrency: int = 5,
) -> ProvenanceIndex:
    """Ingest ``pdf_path`` into a :class:`ProvenanceIndex`.

    Args:
        pdf_path: source PDF (the scanned patient bundle).
        patient_id: optional identifier carried into the index/outputs.
        dpi: rasterization resolution.
        max_pages: cap pages read (smoke runs); ``None`` = all pages.
        concurrency: max in-flight vision reads (bounded by an ``asyncio.Semaphore``).

    Returns:
        A fully-populated index. Rasterization failures propagate (a broken input must not
        masquerade as an empty document); individual page-read failures become ``error``
        pages, never crashes.
    """
    logger.info("[INGEST] building provenance index for %s (patient_id=%r)", pdf_path, patient_id)
    rasterized = rasterize_pdf(pdf_path, dpi=dpi, max_pages=max_pages)
    logger.info("[INGEST] rasterized %d page(s); reading with concurrency=%d", len(rasterized), concurrency)

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _read(page_no: int, png: bytes) -> PageRead:
        async with sem:
            return await read_page(png, page_no, doc_id=f"p{page_no}")

    # Reads run concurrently but results are reassembled in page order for deterministic output.
    pages = await asyncio.gather(*(_read(no, png) for no, png in rasterized))
    pages = sorted(pages, key=lambda p: p.page)

    documents = _group_documents(pages)

    n_ok = sum(1 for p in pages if p.page_status == LineStatus.ok)
    n_empty = sum(1 for p in pages if p.page_status == LineStatus.empty)
    n_error = sum(1 for p in pages if p.page_status == LineStatus.error)
    logger.info(
        "[INGEST] done: %d page(s) -> ok=%d empty=%d error=%d, %d logical document(s)",
        len(pages), n_ok, n_empty, n_error, len(documents),
    )

    return ProvenanceIndex(
        patient_id=patient_id,
        source_path=pdf_path,
        pages=pages,
        documents=documents,
    )
