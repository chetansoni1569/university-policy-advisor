"""Run the five required assessment questions against the RAG pipeline."""

from __future__ import annotations

import json
import sys

from config import get_settings
from rag_pipeline import ConfigurationError, RAGPipeline

ASSESSMENT_QUESTIONS = [
    (
        "Q1",
        "I have 72% attendance this semester. How many attendance marks will I receive, "
        "and am I eligible to appear for the final examination?",
    ),
    (
        "Q2",
        "Within how many days after recovery must a student submit supporting documents "
        "for Medical Leave? What happens if the documents are submitted after this period?",
    ),
    (
        "Q3",
        "What is the monthly subscription fee for using the campus swimming pool "
        "and indoor squash court?",
    ),
    (
        "Q4",
        "What minimum percentage of batch-student support is required to propose a new "
        "student club, and which authority reviews the proposal first?",
    ),
    (
        "Q5",
        "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?",
    ),
]


def main() -> int:
    settings = get_settings()
    pipeline = RAGPipeline(settings=settings)
    status = pipeline.ensure_ready()
    print(
        f"Index status: {status.action} | Collection: {status.collection_name} | "
        f"Chunks: {status.chunk_count}"
    )
    print(f"LLM Provider: {settings.llm_provider} | Model: {settings.llm_model}")
    print("-" * 72)

    all_outputs: list[dict] = []
    had_config_error = False

    for qid, question in ASSESSMENT_QUESTIONS:
        print(f"\n{qid}: {question}")
        try:
            details = pipeline.answer_with_details(question)
            top_hits = [
                f"{c.chunk_id} (p.{c.page_number}, sim={c.similarity:.4f})"
                for c in details.retrieved_chunks[:3]
            ]
            print("Top retrieved:", ", ".join(top_hits) if top_hits else "None")
            print("Result:", json.dumps(details.result, ensure_ascii=False))
            all_outputs.append({"id": qid, "question": question, **details.result})
        except ConfigurationError as exc:
            had_config_error = True
            print(f"ERROR (API key missing): {exc}")
            all_outputs.append(
                {"id": qid, "question": question, "error": str(exc)}
            )

    print("\n" + "=" * 72)
    print(json.dumps(all_outputs, indent=2, ensure_ascii=False))
    return 1 if had_config_error else 0


if __name__ == "__main__":
    sys.exit(main())
