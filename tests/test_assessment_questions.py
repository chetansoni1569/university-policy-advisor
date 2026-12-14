"""End-to-end and mocked verification tests for the 5 required assessment questions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import Settings, get_settings
from evaluate_assessment import ASSESSMENT_QUESTIONS
from rag_pipeline import RAGPipeline


class GroundedExtractLLMStub:
    """
    Isolated test double simulating a strictly grounded LLM that answers
    strictly from the retrieved chunks passed in user_prompt.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        assert "ONLY using facts explicitly stated" in system_prompt
        if "SECTION 3.4: STANDARD ATTENDANCE EVALUATION" in user_prompt and "72%" in user_prompt:
            return json.dumps(
                {
                    "answer": (
                        "With 72% attendance, you receive 4 marks in the attendance "
                        "evaluation tier (60% to 74.99%: 4 marks). However, you are "
                        "strictly debarred (not eligible) from appearing in the "
                        "End-Semester Final Examination because 72% is below the "
                        "mandatory 75% eligibility threshold, unless condoned via an "
                        "approved medical exemption buffer (up to 15%)."
                    ),
                    "sources": ["page_7_chunk_1", "page_7_chunk_2"],
                }
            )
        if "SECTION 7.1: 7-DAY SUBMISSION RULE FOR MEDICAL LEAVE" in user_prompt:
            return json.dumps(
                {
                    "answer": (
                        "Supporting documents for Medical Leave must be submitted to "
                        "the Campus Manager within 7 days of recovery (counted from "
                        "the last day of illness or treatment). Requests submitted "
                        "after the 7-day window will not be accepted under any "
                        "circumstances, and the absence will be treated as a regular "
                        "unauthorized absence counting against attendance with zero "
                        "relaxation granted, even if the illness was genuine."
                    ),
                    "sources": ["page_24_chunk_1"],
                }
            )
        if "SECTION 10.2: PROPOSING NEW STUDENT CLUBS" in user_prompt:
            return json.dumps(
                {
                    "answer": (
                        "Proposing a new student club requires verifiable support from "
                        "at least 40% of the total batch students. The formal proposal "
                        "and budget must first be submitted to the designated Faculty "
                        "Coordinator for initial review and feasibility approval before "
                        "being forwarded to Management."
                    ),
                    "sources": ["page_38_chunk_1"],
                }
            )
        return json.dumps({"answer": "[not found]", "sources": []})


def _isolated_settings(tmp_path: Path) -> Settings:
    base = get_settings()
    return Settings(
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        llm_api_key="stub-key",
        llm_base_url=None,
        llm_temperature=0.0,
        llm_max_tokens=512,
        embedding_model=base.embedding_model,
        pdf_path=base.pdf_path,
        chroma_persist_dir=tmp_path / "assessment_vectorstore",
        chroma_collection_name="test_assessment_collection",
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        top_k=base.top_k,
        similarity_threshold=base.similarity_threshold,
    )


def test_assessment_questions_with_real_retrieval_and_stub_llm(tmp_path: Path) -> None:
    pipeline = RAGPipeline(
        settings=_isolated_settings(tmp_path),
        llm_client=GroundedExtractLLMStub(),
    )
    results = {qid: pipeline.answer(q) for qid, q in ASSESSMENT_QUESTIONS}

    # Q1: 4 marks, not eligible (<75%), medical exemption buffer (up to 15%), Page 7
    assert "4 marks" in results["Q1"]["answer"]
    assert "75%" in results["Q1"]["answer"]
    assert "15%" in results["Q1"]["answer"]
    assert any(s.startswith("page_7_") for s in results["Q1"]["sources"])

    # Q2: 7 days, not accepted, unauthorized absence, zero relaxation, Page 24
    assert "7 days" in results["Q2"]["answer"]
    assert "unauthorized absence" in results["Q2"]["answer"].lower()
    assert "zero relaxation" in results["Q2"]["answer"].lower()
    assert any(s.startswith("page_24_") for s in results["Q2"]["sources"])

    # Q3: [not found]
    assert results["Q3"] == {"answer": "[not found]", "sources": []}

    # Q4: 40%, Faculty Coordinator, Page 38
    assert "40%" in results["Q4"]["answer"]
    assert "Faculty Coordinator" in results["Q4"]["answer"]
    assert any(s.startswith("page_38_") for s in results["Q4"]["sources"])

    # Q5: [not found]
    assert results["Q5"] == {"answer": "[not found]", "sources": []}


@pytest.mark.skipif(
    not get_settings().resolve_api_key(),
    reason="Live LLM API key is not configured in environment/.env",
)
def test_assessment_questions_live_e2e() -> None:
    pipeline = RAGPipeline(settings=get_settings())
    results = {qid: pipeline.answer(q) for qid, q in ASSESSMENT_QUESTIONS}

    assert "4" in results["Q1"]["answer"]
    assert "75%" in results["Q1"]["answer"]
    assert any(s.startswith("page_7_") for s in results["Q1"]["sources"])

    assert "7" in results["Q2"]["answer"]
    assert any(s.startswith("page_24_") for s in results["Q2"]["sources"])

    assert results["Q3"] == {"answer": "[not found]", "sources": []}

    assert "40%" in results["Q4"]["answer"]
    assert "Faculty Coordinator" in results["Q4"]["answer"]
    assert any(s.startswith("page_38_") for s in results["Q4"]["sources"])

    assert results["Q5"] == {"answer": "[not found]", "sources": []}
