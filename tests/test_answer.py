"""Unit tests for strict grounding, [not found] handling, error cases, and answer() API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rag_pipeline
from config import Settings, get_settings
from rag_pipeline import ConfigurationError, RAGPipeline


class StubLLMClient:
    """Deterministic stub LLM client for isolated RAG pipeline testing."""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.response_text


def _test_settings(tmp_path: Path, api_key: str = "dummy-key") -> Settings:
    base = get_settings()
    return Settings(
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        llm_api_key=api_key,
        llm_base_url=None,
        llm_temperature=0.0,
        llm_max_tokens=512,
        embedding_model=base.embedding_model,
        pdf_path=base.pdf_path,
        chroma_persist_dir=tmp_path / "vectorstore",
        chroma_collection_name="test_answer_collection",
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        top_k=base.top_k,
        similarity_threshold=base.similarity_threshold,
    )


def test_empty_questions_return_exact_not_found(tmp_path: Path) -> None:
    stub = StubLLMClient('{"answer": "should not run", "sources": []}')
    pipeline = RAGPipeline(settings=_test_settings(tmp_path), llm_client=stub)

    for blank in ("", "   ", "\n\t"):
        res = pipeline.answer(blank)
        assert res == {"answer": "[not found]", "sources": []}
    assert stub.calls == []


def test_irrelevant_question_rejected_without_llm_call(tmp_path: Path) -> None:
    stub = StubLLMClient('{"answer": "hallucinated", "sources": ["page_1_chunk_1"]}')
    pipeline = RAGPipeline(settings=_test_settings(tmp_path), llm_client=stub)

    res = pipeline.answer("What is the recipe for chocolate chip cookies?")
    assert res == {"answer": "[not found]", "sources": []}
    assert stub.calls == []


def test_missing_api_key_raises_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    pipeline = RAGPipeline(settings=_test_settings(tmp_path, api_key=""))
    with pytest.raises(ConfigurationError):
        pipeline.answer("What is the attendance eligibility threshold for final exams?")


def test_fabricated_source_id_is_rejected(tmp_path: Path) -> None:
    stub = StubLLMClient(
        json.dumps(
            {
                "answer": "Minimum attendance is 75%.",
                "sources": ["fabricated_page_99_chunk_1"],
            }
        )
    )
    pipeline = RAGPipeline(settings=_test_settings(tmp_path), llm_client=stub)

    res = pipeline.answer("What is the minimum attendance required for final exams?")
    assert res == {"answer": "[not found]", "sources": []}


def test_hallucinated_number_is_rejected_by_numeric_validator(tmp_path: Path) -> None:
    # 500 does not appear anywhere on Page 7 or in the question
    stub = StubLLMClient(
        json.dumps(
            {
                "answer": "A student must pay Rs. 500 fine for 72% attendance.",
                "sources": ["page_7_chunk_1", "page_7_chunk_2"],
            }
        )
    )
    pipeline = RAGPipeline(settings=_test_settings(tmp_path), llm_client=stub)

    res = pipeline.answer("I have 72% attendance. Am I eligible for the final exam?")
    assert res == {"answer": "[not found]", "sources": []}


def test_boilerplate_refusal_normalizes_to_exact_not_found(tmp_path: Path) -> None:
    stub = StubLLMClient(
        json.dumps(
            {
                "answer": "The handbook does not mention the exact hostel curfew time.",
                "sources": ["page_33_chunk_1"],
            }
        )
    )
    pipeline = RAGPipeline(settings=_test_settings(tmp_path), llm_client=stub)

    res = pipeline.answer("What is the hostel curfew time for students?")
    assert res == {"answer": "[not found]", "sources": []}


def test_module_level_answer_function_returns_exact_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = StubLLMClient(
        json.dumps(
            {
                "answer": (
                    "Students representing the institution at hackathons must wear "
                    "strictly formal attire (Indian or Western formals)."
                ),
                "sources": ["page_45_chunk_1"],
            }
        )
    )
    pipeline = RAGPipeline(settings=_test_settings(tmp_path), llm_client=stub)
    monkeypatch.setattr(rag_pipeline, "_DEFAULT_PIPELINE", pipeline)

    res = rag_pipeline.answer("What is the dress code for hackathons?")
    assert set(res.keys()) == {"answer", "sources"}
    assert isinstance(res["answer"], str)
    assert res["sources"] == ["page_45_chunk_1"]
    rag_pipeline.reset_pipeline()
