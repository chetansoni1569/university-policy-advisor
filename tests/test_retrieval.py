"""Tests for embedding generation, ChromaDB persistence, and semantic retrieval."""

from __future__ import annotations

import math
from pathlib import Path

from config import Settings, get_settings
from embeddings import EmbeddingModel
from vector_store import ChromaVectorStore


def _make_settings(tmp_path: Path, chunk_size: int = 950, chunk_overlap: int = 150) -> Settings:
    base = get_settings()
    return Settings(
        llm_provider=base.llm_provider,
        llm_model=base.llm_model,
        llm_api_key="test-key",
        llm_base_url=None,
        llm_temperature=0.0,
        llm_max_tokens=512,
        embedding_model=base.embedding_model,
        pdf_path=base.pdf_path,
        chroma_persist_dir=tmp_path / "chroma_db",
        chroma_collection_name="test_policy_handbook",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=4,
        similarity_threshold=0.43,
    )


def test_embedding_generation_shape_and_normalization() -> None:
    embedder = EmbeddingModel()
    doc_vecs = embedder.embed_documents(["Attendance requirement is 75%."])
    query_vec = embedder.embed_query("What is the attendance requirement?")

    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 384
    assert len(query_vec) == 384
    norm = math.sqrt(sum(v * v for v in query_vec))
    assert abs(norm - 1.0) < 1e-4


def test_chromadb_persistence_reload_and_config_rebuild(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(settings.embedding_model)

    store1 = ChromaVectorStore(settings.chroma_persist_dir, settings.chroma_collection_name)
    first_status = store1.ensure_indexed(settings, embedder)
    assert first_status.action == "rebuilt"
    assert first_status.chunk_count > 0

    # New instance pointing to the same directory must reload without regenerating embeddings
    store2 = ChromaVectorStore(settings.chroma_persist_dir, settings.chroma_collection_name)
    second_status = store2.ensure_indexed(settings, embedder)
    assert second_status.action == "reloaded"
    assert second_status.chunk_count == first_status.chunk_count
    assert second_status.fingerprint == first_status.fingerprint

    # Changing chunk size must trigger a clean rebuild with zero duplicate records
    changed_settings = _make_settings(tmp_path, chunk_size=750, chunk_overlap=120)
    rebuilt_status = store2.ensure_indexed(changed_settings, embedder)
    assert rebuilt_status.action == "rebuilt"
    assert rebuilt_status.fingerprint != first_status.fingerprint
    collection = store2.get_collection_if_exists()
    assert collection is not None
    assert collection.count() == rebuilt_status.chunk_count


def test_semantic_retrieval_relevance_and_threshold_gate(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = EmbeddingModel(settings.embedding_model)
    store = ChromaVectorStore(settings.chroma_persist_dir, settings.chroma_collection_name)
    store.ensure_indexed(settings, embedder)

    # Relevant queries retrieve the exact policy pages above threshold
    q1 = "I have 72% attendance this semester. How many attendance marks will I receive?"
    hits_q1 = store.query(embedder.embed_query(q1), top_k=4)
    assert hits_q1[0].page_number == 7
    assert hits_q1[0].similarity >= settings.similarity_threshold

    q2 = "Within how many days after recovery must Medical Leave documents be submitted?"
    hits_q2 = store.query(embedder.embed_query(q2), top_k=4)
    assert hits_q2[0].page_number == 24
    assert hits_q2[0].similarity >= settings.similarity_threshold

    q4 = "Minimum batch support percentage to propose a new student club and first authority?"
    hits_q4 = store.query(embedder.embed_query(q4), top_k=4)
    assert hits_q4[0].page_number == 38
    assert hits_q4[0].similarity >= settings.similarity_threshold

    # Out-of-scope queries stay below threshold
    q3 = "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?"
    hits_q3 = store.query(embedder.embed_query(q3), top_k=4)
    assert all(h.similarity < settings.similarity_threshold for h in hits_q3)

    q5 = "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?"
    hits_q5 = store.query(embedder.embed_query(q5), top_k=4)
    assert all(h.similarity < settings.similarity_threshold for h in hits_q5)
