"""Retrieval-Augmented Generation pipeline with strict PDF grounding and validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from config import Settings, get_settings
from embeddings import EmbeddingModel
from vector_store import ChromaVectorStore, IndexStatus, RetrievedChunk

NOT_FOUND_TEXT = "[not found]"

SYSTEM_PROMPT = """You are the University Academic & Hostel Policy Advisor for Mirai School of Technology.
Your ONLY knowledge source is the set of retrieved excerpts from the official PDF handbook provided in the user prompt.

CRITICAL GROUNDING RULES:
1. Answer ONLY using facts explicitly stated in the retrieved handbook excerpts.
2. NEVER use outside knowledge, assumptions, or general university policies.
3. NEVER invent or extrapolate numbers, marks, percentages, prices, fees, dates, days, passwords, Wi-Fi credentials, rules, or approving authorities.
4. Notice that some handbook pages contain generic archival/overview boilerplate (e.g., stating that records are archived or referring to numbered sections for thresholds). Generic boilerplate does NOT answer specific policy questions.
5. If the retrieved excerpts do NOT explicitly contain the information needed to answer the question, respond with exact "[not found]" and an empty sources list [].
6. Every claim, number, and policy condition in your answer MUST have direct support in the retrieved excerpts.

OUTPUT FORMAT:
Respond with a valid JSON object ONLY (no markdown prose outside JSON):
{
  "answer": "<concise grounded answer, OR exact [not found]>",
  "sources": ["<exact chunk_id used>", ...]
}
If the answer is "[not found]", "sources" MUST be [].
"""

_REFUSAL_PATTERNS = (
    "[not found]",
    "not found in the",
    "not mentioned in the",
    "not provided in the",
    "not specified in the",
    "not stated in the",
    "does not contain",
    "does not mention",
    "does not specify",
    "does not provide",
    "no information available",
    "no explicit information",
    "cannot be determined from the",
    "unable to find",
)


class ConfigurationError(RuntimeError):
    """Raised when required LLM provider credentials or configuration are missing."""


class LLMGenerationError(RuntimeError):
    """Raised when the configured LLM API call fails."""


class LLMClient(Protocol):
    """Protocol for pluggable LLM completion backends."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return raw model output text."""


class GeminiLLMClient:
    """Google Gemini API backend using the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=self._types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=self._temperature,
                    max_output_tokens=self._max_tokens,
                    response_mime_type="application/json",
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            raise LLMGenerationError(f"Gemini API request failed: {exc}") from exc


class OpenAILLMClient:
    """OpenAI or OpenAI-compatible chat completions backend."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        base_url: str | None = None,
    ) -> None:
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            return content.strip()
        except Exception as exc:
            raise LLMGenerationError(f"OpenAI API request failed: {exc}") from exc


def build_llm_client(settings: Settings) -> LLMClient:
    """Construct the configured LLM client from Settings."""
    api_key = settings.resolve_api_key()
    if not api_key:
        raise ConfigurationError(
            f"Missing API key for LLM provider '{settings.llm_provider}'. "
            "Set LLM_API_KEY (or provider-specific key) in your .env file."
        )

    provider = settings.llm_provider.lower()
    if provider == "gemini":
        return GeminiLLMClient(
            api_key=api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if provider in {"openai", "openai_compatible"}:
        return OpenAILLMClient(
            api_key=api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            base_url=settings.llm_base_url,
        )
    raise ConfigurationError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. "
        "Supported values: 'gemini', 'openai', 'openai_compatible'."
    )


@dataclass(frozen=True)
class RAGResponseDetails:
    """Full pipeline output including strict answer payload and retrieval diagnostics."""

    result: dict[str, Any]
    retrieved_chunks: list[RetrievedChunk]
    accepted_chunks: list[RetrievedChunk]
    index_status: IndexStatus


def _not_found_payload() -> dict[str, Any]:
    return {"answer": NOT_FOUND_TEXT, "sources": []}


def _format_context_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    sections: list[str] = []
    for chunk in chunks:
        sections.append(
            f"[CHUNK_ID: {chunk.chunk_id} | PAGE: {chunk.page_number} | "
            f"SIMILARITY: {chunk.similarity:.4f}]\n{chunk.text}"
        )
    context_block = "\n\n---\n\n".join(sections)
    return (
        f"RETRIEVED HANDBOOK EXCERPTS:\n\n{context_block}\n\n"
        f"STUDENT QUESTION:\n{question.strip()}\n\n"
        "Remember: Return ONLY JSON with keys 'answer' and 'sources'. "
        "If not explicitly supported by the excerpts above, return "
        '{"answer": "[not found]", "sources": []}.'
    )


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_llm_output(raw_text: str) -> tuple[str, list[str]]:
    cleaned = _strip_code_fences(raw_text)
    if not cleaned or cleaned.lower() == NOT_FOUND_TEXT:
        return NOT_FOUND_TEXT, []

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            ans = str(payload.get("answer", "")).strip()
            raw_sources = payload.get("sources") or []
            if isinstance(raw_sources, list):
                sources = [str(item).strip() for item in raw_sources if str(item).strip()]
            else:
                sources = []
            return ans or NOT_FOUND_TEXT, sources
    except json.JSONDecodeError:
        pass

    # Fallback: locate embedded JSON object if model emitted stray wrapper text
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            payload = json.loads(match.group(0))
            if isinstance(payload, dict):
                ans = str(payload.get("answer", "")).strip()
                raw_sources = payload.get("sources") or []
                sources = (
                    [str(item).strip() for item in raw_sources if str(item).strip()]
                    if isinstance(raw_sources, list)
                    else []
                )
                return ans or NOT_FOUND_TEXT, sources
        except json.JSONDecodeError:
            pass

    return cleaned, []


def _extract_numeric_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in re.findall(r"\d+(?:\.\d+)?", text):
        normalized = raw.rstrip("0").rstrip(".") if "." in raw else raw
        tokens.add(raw)
        if normalized:
            tokens.add(normalized)
    return tokens


def _validate_and_normalize(
    raw_answer: str,
    raw_sources: list[str],
    accepted_chunks: list[RetrievedChunk],
    question: str,
) -> dict[str, Any]:
    """Enforce strict grounding, exact [not found] format, and source validity."""
    answer_text = raw_answer.strip()
    lowered = answer_text.lower()

    if not answer_text or any(pattern in lowered for pattern in _REFUSAL_PATTERNS):
        return _not_found_payload()

    valid_chunk_map = {chunk.chunk_id: chunk for chunk in accepted_chunks}
    validated_sources: list[str] = []
    seen: set[str] = set()
    for src in raw_sources:
        if src in valid_chunk_map and src not in seen:
            validated_sources.append(src)
            seen.add(src)

    # Require at least one valid retrieved chunk ID for any non-[not found] answer
    if not validated_sources:
        return _not_found_payload()

    # Numeric grounding check: reject fabricated numbers absent from cited chunks & question
    cited_text = " ".join(valid_chunk_map[cid].text for cid in validated_sources)
    allowed_numbers = _extract_numeric_tokens(cited_text + " " + question)
    answer_numbers = {
        raw.rstrip("0").rstrip(".") if "." in raw else raw
        for raw in re.findall(r"\d+(?:\.\d+)?", answer_text)
    }
    if not answer_numbers.issubset(allowed_numbers):
        return _not_found_payload()

    return {"answer": answer_text, "sources": validated_sources}


class RAGPipeline:
    """End-to-end strictly grounded RAG pipeline over the policy handbook."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbeddingModel | None = None,
        vector_store: ChromaVectorStore | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or EmbeddingModel(self.settings.embedding_model)
        self.vector_store = vector_store or ChromaVectorStore(
            persist_dir=self.settings.chroma_persist_dir,
            collection_name=self.settings.chroma_collection_name,
        )
        self._llm_client = llm_client
        self._index_status: IndexStatus | None = None

    def ensure_ready(self, force_rebuild: bool = False) -> IndexStatus:
        """Ensure the persistent ChromaDB index is loaded or built."""
        if self._index_status is None or force_rebuild:
            self._index_status = self.vector_store.ensure_indexed(
                settings=self.settings,
                embedder=self.embedder,
                force_rebuild=force_rebuild,
            )
        return self._index_status

    def retrieve(self, question: str) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Retrieve top_k chunks and filter them by the configured similarity threshold."""
        self.ensure_ready()
        query_vector = self.embedder.embed_query(question)
        retrieved = self.vector_store.query(
            query_embedding=query_vector,
            top_k=self.settings.top_k,
        )
        accepted = [
            chunk
            for chunk in retrieved
            if chunk.similarity >= self.settings.similarity_threshold
        ]
        return retrieved, accepted

    def answer_with_details(self, question: str) -> RAGResponseDetails:
        """Run full RAG pipeline and return strict result alongside retrieval details."""
        index_status = self.ensure_ready()

        if not isinstance(question, str) or not question.strip():
            return RAGResponseDetails(
                result=_not_found_payload(),
                retrieved_chunks=[],
                accepted_chunks=[],
                index_status=index_status,
            )

        retrieved, accepted = self.retrieve(question)
        if not accepted:
            return RAGResponseDetails(
                result=_not_found_payload(),
                retrieved_chunks=retrieved,
                accepted_chunks=[],
                index_status=index_status,
            )

        client = self._llm_client or build_llm_client(self.settings)
        user_prompt = _format_context_prompt(question=question, chunks=accepted)
        raw_output = client.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
        raw_answer, raw_sources = _parse_llm_output(raw_output)
        validated = _validate_and_normalize(
            raw_answer=raw_answer,
            raw_sources=raw_sources,
            accepted_chunks=accepted,
            question=question,
        )
        return RAGResponseDetails(
            result=validated,
            retrieved_chunks=retrieved,
            accepted_chunks=accepted,
            index_status=index_status,
        )

    def answer(self, question: str) -> dict[str, Any]:
        """Answer a student policy question with strict PDF grounding."""
        return self.answer_with_details(question).result


_DEFAULT_PIPELINE: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    """Return a cached default RAGPipeline instance."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = RAGPipeline()
    return _DEFAULT_PIPELINE


def reset_pipeline() -> None:
    """Clear the cached default pipeline (useful when env or config changes)."""
    global _DEFAULT_PIPELINE
    _DEFAULT_PIPELINE = None


def answer(question: str) -> dict[str, Any]:
    """
    Required public interface for the University Academic & Hostel Policy Advisor.

    Returns:
        {
            "answer": <str>,
            "sources": [<page_or_chunk_id>, ...]
        }
    """
    return get_pipeline().answer(question)
