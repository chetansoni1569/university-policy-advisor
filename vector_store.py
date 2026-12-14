"""Persistent ChromaDB vector store with fingerprint-based rebuild detection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from config import Settings
from embeddings import EmbeddingModel
from pdf_processor import IngestionReport, compute_file_sha256, extract_and_chunk_pdf


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved PDF chunk with its similarity score and metadata."""

    chunk_id: str
    text: str
    page_number: int
    source: str
    section_heading: str
    similarity: float
    distance: float


@dataclass(frozen=True)
class IndexStatus:
    """Result of ensuring the ChromaDB collection is populated and up to date."""

    action: str  # "reloaded" or "rebuilt"
    collection_name: str
    chunk_count: int
    fingerprint: str
    ingestion_report: IngestionReport | None = None


def build_ingestion_fingerprint(
    pdf_sha256: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Create a deterministic fingerprint for the source PDF and ingestion config."""
    raw = f"{pdf_sha256}|{embedding_model}|{chunk_size}|{chunk_overlap}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ChromaVectorStore:
    """Manages persistent ChromaDB storage and cosine-similarity retrieval."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))

    def get_collection_if_exists(self) -> chromadb.Collection | None:
        """Return the existing ChromaDB collection if present, else None."""
        existing = [col.name for col in self._client.list_collections()]
        if self.collection_name not in existing:
            return None
        return self._client.get_collection(name=self.collection_name)

    def ensure_indexed(
        self,
        settings: Settings,
        embedder: EmbeddingModel,
        force_rebuild: bool = False,
    ) -> IndexStatus:
        """Load existing collection if valid; rebuild only when source or config changed."""
        if not settings.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {settings.pdf_path}")

        pdf_sha256 = compute_file_sha256(settings.pdf_path)
        expected_fp = build_ingestion_fingerprint(
            pdf_sha256=pdf_sha256,
            embedding_model=settings.embedding_model,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        if not force_rebuild:
            collection = self.get_collection_if_exists()
            if collection is not None:
                count = collection.count()
                meta = collection.metadata or {}
                if count > 0 and meta.get("ingestion_fingerprint") == expected_fp:
                    return IndexStatus(
                        action="reloaded",
                        collection_name=self.collection_name,
                        chunk_count=count,
                        fingerprint=expected_fp,
                        ingestion_report=None,
                    )

        # Rebuild cleanly to prevent duplicate records or stale configuration
        existing = [col.name for col in self._client.list_collections()]
        if self.collection_name in existing:
            self._client.delete_collection(name=self.collection_name)

        chunks, report = extract_and_chunk_pdf(
            pdf_path=settings.pdf_path,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        texts = [chunk.text for chunk in chunks]
        embeddings = embedder.embed_documents(texts)

        collection = self._client.create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "ingestion_fingerprint": expected_fp,
                "source_file": settings.pdf_path.name,
                "embedding_model": settings.embedding_model,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "total_pages": report.total_pages,
            },
        )

        collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[chunk.to_metadata() for chunk in chunks],
        )

        return IndexStatus(
            action="rebuilt",
            collection_name=self.collection_name,
            chunk_count=len(chunks),
            fingerprint=expected_fp,
            ingestion_report=report,
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Query the persistent ChromaDB collection and return scored chunks."""
        collection = self.get_collection_if_exists()
        if collection is None or collection.count() == 0:
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' is not indexed."
            )

        n_results = min(max(1, top_k), collection.count())
        results: dict[str, Any] = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            distance = float(dist)
            similarity = max(0.0, min(1.0, 1.0 - distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or chunk_id),
                    text=str(doc_text or ""),
                    page_number=int(meta.get("page_number", 0)),
                    source=str(meta.get("source", "")),
                    section_heading=str(meta.get("section_heading", "")),
                    similarity=similarity,
                    distance=distance,
                )
            )

        retrieved.sort(key=lambda item: item.similarity, reverse=True)
        return retrieved
