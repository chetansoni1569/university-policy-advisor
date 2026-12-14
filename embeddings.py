"""Sentence-Transformers embedding generation with model caching."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model (prefer local cache first)."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


class EmbeddingModel:
    """Wrapper around SentenceTransformer for normalized document and query embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = _load_sentence_transformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate L2-normalized embeddings for a sequence of document chunks."""
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Generate an L2-normalized embedding for a single query string."""
        if not text or not text.strip():
            raise ValueError("Query text must not be empty.")
        vector = self._model.encode(
            text.strip(),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
