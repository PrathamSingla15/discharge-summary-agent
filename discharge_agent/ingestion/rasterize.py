"""Rasterize a source PDF to per-page PNG images.

The patient bundle is scanned images (§6.1 of the brief), so plain text extraction
returns little/nothing — we render each page to a bitmap and hand it to the vision
model downstream. PyMuPDF (``fitz``) does the rendering; nothing here is LLM-dependent,
so this module is fully testable without an API key.
"""
from __future__ import annotations

import logging

import fitz  # PyMuPDF

from discharge_agent.config import settings

logger = logging.getLogger(__name__)

# 72 is the PDF's native point-per-inch; the zoom factor scales it to the target DPI.
_PDF_BASE_DPI = 72.0


def rasterize_pdf(
    pdf_path: str,
    dpi: int = settings.raster_dpi,
    max_pages: int | None = None,
) -> list[tuple[int, bytes]]:
    """Render each page of ``pdf_path`` to PNG bytes.

    Args:
        pdf_path: path to the source PDF.
        dpi: render resolution; higher = sharper handwriting but larger images.
        max_pages: if set, only the first N pages are rendered (useful for smoke runs).

    Returns:
        ``[(page_no_1based, png_bytes), ...]`` in page order.

    Raises:
        FileNotFoundError / RuntimeError (or fitz errors) if the file is missing or
        corrupt. The caller decides how to surface this; we do not swallow it here so
        a broken input is never mistaken for an empty document.
    """
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:  # missing file, not a PDF, corrupt header, ...
        raise RuntimeError(f"failed to open PDF {pdf_path!r}: {e}") from e

    zoom = dpi / _PDF_BASE_DPI
    matrix = fitz.Matrix(zoom, zoom)

    pages: list[tuple[int, bytes]] = []
    try:
        total = doc.page_count
        limit = total if max_pages is None else min(max_pages, total)
        logger.info("[INGEST] rasterizing %d/%d page(s) of %s at %d dpi", limit, total, pdf_path, dpi)
        for idx in range(limit):
            page = doc.load_page(idx)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            pages.append((idx + 1, pix.tobytes("png")))
    finally:
        doc.close()

    return pages
