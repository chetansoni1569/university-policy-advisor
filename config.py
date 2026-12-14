"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Immutable configuration settings for the RAG pipeline."""

    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_base_url: str | None
    llm_temperature: float
    llm_max_tokens: int
    embedding_model: str
    pdf_path: Path
    chroma_persist_dir: Path
    chroma_collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float

    def resolve_api_key(self) -> str:
        """Return the active API key, falling back to provider-specific env vars."""
        key = self.llm_api_key.strip()
        if key and key != "your_api_key_here":
            return key
        provider = self.llm_provider.lower()
        if provider == "gemini":
            return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if provider in {"openai", "openai_compatible"}:
            return (os.getenv("OPENAI_API_KEY") or "").strip()
        return ""


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def get_settings(env_file: str | Path | None = None) -> Settings:
    """Load environment variables and build a Settings instance."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=True)
    else:
        load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    default_model = "gemini-3.5-flash-lite" if provider == "gemini" else "gpt-4o-mini"

    return Settings(
        llm_provider=provider,
        llm_model=os.getenv("LLM_MODEL", default_model).strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip() or None,
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        pdf_path=_resolve_path(
            os.getenv("PDF_PATH", "data/mirai_academic_and_hostel_handbook_50p.pdf")
        ),
        chroma_persist_dir=_resolve_path(os.getenv("CHROMA_PERSIST_DIR", "vectorstore")),
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME", "mirai_policy_handbook"
        ).strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "950")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("TOP_K", "4")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.43")),
    )
