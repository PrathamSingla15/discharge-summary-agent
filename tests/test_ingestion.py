"""Tests for the ingestion module.

These run WITHOUT an API key: rasterization is local (PyMuPDF), and every test that
touches the vision model monkeypatches ``call_vision`` so no live call is made.
The cases pin down the contracts that matter for clinical safety:
  * rasterization actually produces PNG images from the real bundle;
  * a good vision response parses into a PageRead with the right line statuses;
  * a blank page -> ``empty`` while a *failed* read -> ``error`` (these must stay DISTINCT);
  * ``[ILLEGIBLE]`` regions are flagged, never silently turned into clean text;
  * markdown-fenced JSON still parses.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from discharge_agent.ingestion import build_provenance_index, rasterize_pdf, read_page
from discharge_agent.ingestion import vision as vision_mod
from discharge_agent.schemas import LineStatus, ProvenanceIndex

# The one provided patient bundle (71 scanned pages). Bundled in the repo's data/ dir.
REAL_PDF = Path(__file__).resolve().parents[1] / "data" / "patient2.pdf"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------- rasterize (no API key)
@pytest.mark.skipif(not REAL_PDF.exists(), reason=f"sample PDF not found at {REAL_PDF}")
def test_rasterize_real_pdf_yields_png_pages():
    pages = rasterize_pdf(str(REAL_PDF), max_pages=3)
    assert len(pages) > 0
    page_no, png = pages[0]
    assert page_no == 1
    assert isinstance(png, (bytes, bytearray))
    assert bytes(png[:8]) == PNG_MAGIC  # real PNG signature
    # page numbers are 1-based and in order
    assert [p for p, _ in pages] == list(range(1, len(pages) + 1))


def test_rasterize_missing_file_raises():
    with pytest.raises(Exception):
        rasterize_pdf("/no/such/file.pdf")


# --------------------------------------------------------------------------- read_page (monkeypatched)
@pytest.mark.asyncio
async def test_read_page_parses_lines(monkeypatch):
    payload = {
        "page_status": "ok",
        "doc_type": "discharge_summary",
        "lines": [
            {"line_no": 1, "text": "Diagnosis: Acute Gastroenteritis", "illegible": False},
            {"line_no": 2, "text": "RBS 496 mg/dL", "illegible": False},
        ],
    }

    async def fake_vision(image_b64, prompt, **kwargs):
        return json.dumps(payload)

    monkeypatch.setattr(vision_mod, "call_vision", fake_vision)

    page = await read_page(b"fakepng", page_no=1)
    assert page.page == 1
    assert page.doc_id == "p1"
    assert page.page_status == LineStatus.ok
    assert len(page.lines) == 2
    assert page.lines[0].text == "Diagnosis: Acute Gastroenteritis"
    assert all(ln.status == LineStatus.ok for ln in page.lines)
    assert "RBS 496 mg/dL" in page.raw_text
    assert "doc_type=discharge_summary" in page.note


@pytest.mark.asyncio
async def test_read_page_error_on_exception(monkeypatch):
    async def boom(image_b64, prompt, **kwargs):
        raise RuntimeError("vision timeout")

    monkeypatch.setattr(vision_mod, "call_vision", boom)

    page = await read_page(b"fakepng", page_no=7)
    assert page.page_status == LineStatus.error          # NOT empty
    assert page.lines == []
    assert "vision timeout" in page.note


@pytest.mark.asyncio
async def test_read_page_empty_distinct_from_error(monkeypatch):
    async def blank(image_b64, prompt, **kwargs):
        return json.dumps({"page_status": "empty", "lines": []})

    monkeypatch.setattr(vision_mod, "call_vision", blank)

    page = await read_page(b"fakepng", page_no=71)
    assert page.page_status == LineStatus.empty          # genuinely blank
    assert page.page_status != LineStatus.error          # distinct from a failed read
    assert page.lines == []


@pytest.mark.asyncio
async def test_read_page_flags_illegible(monkeypatch):
    payload = {
        "page_status": "ok",
        "lines": [
            {"line_no": 1, "text": "Inj. [ILLEGIBLE] 1-0-1", "illegible": True},
            {"line_no": 2, "text": "Tab Paracetamol 650mg", "illegible": False},
        ],
    }

    async def fake_vision(image_b64, prompt, **kwargs):
        return json.dumps(payload)

    monkeypatch.setattr(vision_mod, "call_vision", fake_vision)

    page = await read_page(b"fakepng", page_no=45)
    assert page.lines[0].status == LineStatus.illegible
    assert page.lines[1].status == LineStatus.ok
    # the illegible token is preserved verbatim — never resolved to a guessed drug name
    assert "[ILLEGIBLE]" in page.lines[0].text


@pytest.mark.asyncio
async def test_read_page_tolerates_markdown_fences(monkeypatch):
    fenced = "```json\n" + json.dumps({"page_status": "ok", "lines": [{"line_no": 1, "text": "hello"}]}) + "\n```"

    async def fenced_vision(image_b64, prompt, **kwargs):
        return fenced

    monkeypatch.setattr(vision_mod, "call_vision", fenced_vision)

    page = await read_page(b"fakepng", page_no=1)
    assert page.page_status == LineStatus.ok
    assert page.lines[0].text == "hello"


@pytest.mark.asyncio
async def test_read_page_malformed_json_is_error(monkeypatch):
    async def garbage(image_b64, prompt, **kwargs):
        return "this is not json at all"

    monkeypatch.setattr(vision_mod, "call_vision", garbage)

    page = await read_page(b"fakepng", page_no=3)
    assert page.page_status == LineStatus.error


# --------------------------------------------------------------------------- build_provenance_index
@pytest.mark.skipif(not REAL_PDF.exists(), reason=f"sample PDF not found at {REAL_PDF}")
@pytest.mark.asyncio
async def test_build_index_with_mocked_vision(monkeypatch):
    """End-to-end ingest of the first few real pages with the vision call stubbed out."""
    call_count = {"n": 0}

    async def fake_vision(image_b64, prompt, **kwargs):
        call_count["n"] += 1
        return json.dumps({
            "page_status": "ok",
            "doc_type": "lab_report",
            "lines": [{"line_no": 1, "text": f"line on a page", "illegible": False}],
        })

    monkeypatch.setattr(vision_mod, "call_vision", fake_vision)

    index = await build_provenance_index(str(REAL_PDF), patient_id="patient2", max_pages=3, concurrency=2)
    assert isinstance(index, ProvenanceIndex)
    assert index.patient_id == "patient2"
    assert index.source_path == str(REAL_PDF)
    assert len(index.pages) == 3
    assert [p.page for p in index.pages] == [1, 2, 3]   # reassembled in order despite concurrency
    assert call_count["n"] == 3
    # consecutive same-doc_type pages grouped into one logical document (best-effort metadata)
    assert len(index.documents) == 1
    assert index.documents[0].doc_type == "lab_report"
    assert index.documents[0].pages == [1, 2, 3]
