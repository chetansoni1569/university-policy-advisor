"""PDF ingestion and page-aware text chunking using PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


class PDFIngestionError(RuntimeError):
    """Raised when the source PDF cannot be opened or produces no valid text."""


@dataclass(frozen=True)
class PageContent:
    """Extracted text for a single PDF page."""

    page_number: int
    text: str
    section_heading: str


@dataclass(frozen=True)
class DocumentChunk:
    """A single page-aware chunk ready for embedding and storage."""

    chunk_id: str
    text: str
    page_number: int
    source: str
    section_heading: str

    def to_metadata(self) -> dict[str, str | int]:
        """Return ChromaDB-compatible metadata for this chunk."""
        return {
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section_heading": self.section_heading,
        }


@dataclass
class IngestionReport:
    """Summary of PDF extraction and chunking diagnostics."""

    source_path: str
    source_sha256: str
    total_pages: int
    processed_pages: int
    empty_pages: list[int] = field(default_factory=list)
    failed_pages: dict[int, str] = field(default_factory=dict)
    total_chunks: int = 0


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _detect_section_heading(text: str) -> str:
    """Extract the primary section or module heading from a page's text."""
    for pattern in (
        r"^(SECTION\s+\d+(?:\.\d+)?:\s*.+)$",
        r"^(CHAPTER\s+\d+\s*\|\s*MODULE\s+\d+(?:\.\d+)?:\s*.+)$",
    ):
        match = re.search(pattern, text, flags=re.MULTILINE)
        if match:
            return match.group(1).strip()
    return ""


def _split_oversized_line(line: str, chunk_size: int) -> list[str]:
    """Split a single line longer than chunk_size on word boundaries."""
    words = line.split()
    if not words:
        return []
    parts: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        add_len = len(word) + (1 if current else 0)
        if current and current_len + add_len > chunk_size:
            parts.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += add_len
    if current:
        parts.append(" ".join(current))
    return parts


def chunk_page_text(
    page: PageContent,
    source_name: str,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split a single page's text into deterministic, overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    raw_lines = [line.strip() for line in page.text.splitlines() if line.strip()]
    lines: list[str] = []
    for line in raw_lines:
        if len(line) > chunk_size:
            lines.extend(_split_oversized_line(line, chunk_size))
        else:
            lines.append(line)

    if not lines:
        return []

    chunks: list[DocumentChunk] = []
    start_idx = 0
    chunk_num = 1
    total_lines = len(lines)

    while start_idx < total_lines:
        current_lines: list[str] = []
        current_len = 0
        idx = start_idx

        while idx < total_lines:
            line = lines[idx]
            add_len = len(line) + (1 if current_lines else 0)
            if current_lines and current_len + add_len > chunk_size:
                break
            current_lines.append(line)
            current_len += add_len
            idx += 1

        chunk_text = "\n".join(current_lines).strip()
        if chunk_text:
            chunk_id = f"page_{page.page_number}_chunk_{chunk_num}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    page_number=page.page_number,
                    source=source_name,
                    section_heading=page.section_heading,
                )
            )
            chunk_num += 1

        if idx >= total_lines:
            break

        # Step back from idx to keep up to chunk_overlap characters of context,
        # always advancing at least 1 line beyond start_idx to avoid loops/duplicates.
        overlap_chars = 0
        next_start = idx
        while next_start > start_idx + 1:
            candidate = lines[next_start - 1]
            added = len(candidate) + (1 if next_start < idx else 0)
            if overlap_chars + added > chunk_overlap:
                break
            overlap_chars += added
            next_start -= 1

        start_idx = max(next_start, start_idx + 1)

    return chunks


def extract_and_chunk_pdf(
    pdf_path: str | Path,
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> tuple[list[DocumentChunk], IngestionReport]:
    """Extract text page by page from a PDF and return chunks plus an ingestion report."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    source_sha256 = compute_file_sha256(path)

    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise PDFIngestionError(f"Failed to open PDF '{path}': {exc}") from exc

    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise PDFIngestionError(f"PDF '{path}' contains 0 pages.")

        empty_pages: list[int] = []
        failed_pages: dict[int, str] = {}
        all_chunks: list[DocumentChunk] = []
        processed_pages = 0

        for page_index in range(total_pages):
            page_number = page_index + 1
            try:
                raw_text = doc[page_index].get_text("text")
            except Exception as exc:
                failed_pages[page_number] = str(exc)
                continue

            cleaned_text = raw_text.strip()
            if not cleaned_text:
                empty_pages.append(page_number)
                continue

            processed_pages += 1
            heading = _detect_section_heading(cleaned_text)
            page_content = PageContent(
                page_number=page_number,
                text=cleaned_text,
                section_heading=heading,
            )
            page_chunks = chunk_page_text(
                page=page_content,
                source_name=path.name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(page_chunks)
    finally:
        doc.close()

    if not all_chunks:
        raise PDFIngestionError(
            f"No text chunks could be extracted from '{path}'. "
            f"Empty pages: {empty_pages}, Failed pages: {failed_pages}"
        )

    report = IngestionReport(
        source_path=str(path),
        source_sha256=source_sha256,
        total_pages=total_pages,
        processed_pages=processed_pages,
        empty_pages=empty_pages,
        failed_pages=failed_pages,
        total_chunks=len(all_chunks),
    )
    return all_chunks, report
