"""Tests for PDF ingestion and page-aware chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import get_settings
from pdf_processor import (
    PDFIngestionError,
    PageContent,
    chunk_page_text,
    extract_and_chunk_pdf,
)


def test_pdf_loads_and_processes_all_50_pages() -> None:
    settings = get_settings()
    chunks, report = extract_and_chunk_pdf(
        pdf_path=settings.pdf_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    assert report.total_pages == 50
    assert report.processed_pages == 50
    assert report.empty_pages == []
    assert report.failed_pages == {}
    assert report.total_chunks == len(chunks)
    assert len(chunks) >= 50


def test_chunks_preserve_metadata_and_deterministic_ids() -> None:
    settings = get_settings()
    chunks_first, _ = extract_and_chunk_pdf(
        settings.pdf_path, settings.chunk_size, settings.chunk_overlap
    )
    chunks_second, _ = extract_and_chunk_pdf(
        settings.pdf_path, settings.chunk_size, settings.chunk_overlap
    )

    assert [c.chunk_id for c in chunks_first] == [c.chunk_id for c in chunks_second]
    ids = [c.chunk_id for c in chunks_first]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique."

    for chunk in chunks_first:
        meta = chunk.to_metadata()
        assert 1 <= meta["page_number"] <= 50
        assert meta["chunk_id"] == chunk.chunk_id
        assert meta["chunk_id"].startswith(f"page_{meta['page_number']}_chunk_")
        assert meta["source"] == settings.pdf_path.name


def test_policy_clauses_preserved_on_key_pages() -> None:
    settings = get_settings()
    chunks, _ = extract_and_chunk_pdf(
        settings.pdf_path, settings.chunk_size, settings.chunk_overlap
    )
    page_texts = {
        page: "\n".join(c.text for c in chunks if c.page_number == page)
        for page in (7, 18, 24, 38, 45)
    }

    assert "60% to 74.99%: 4 marks" in page_texts[7]
    assert "75% attendance" in page_texts[7]
    assert "medical exemption buffer (up to 15%)" in page_texts[7]
    assert "Rs. 100 per day" in page_texts[18]
    assert "within 7 days of recovery" in page_texts[24]
    assert "zero relaxation granted" in page_texts[24]
    assert "at least 40%" in page_texts[38]
    assert "Faculty Coordinator" in page_texts[38]
    assert "strictly formal attire" in page_texts[45]


def test_missing_pdf_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_and_chunk_pdf(tmp_path / "does_not_exist.pdf")


def test_invalid_pdf_raises_ingestion_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(PDFIngestionError):
        extract_and_chunk_pdf(bad_pdf)


def test_chunk_page_text_rejects_invalid_overlap() -> None:
    page = PageContent(page_number=1, text="line1\nline2", section_heading="")
    with pytest.raises(ValueError):
        chunk_page_text(page, "test.pdf", chunk_size=100, chunk_overlap=100)
