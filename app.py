"""Streamlit UI for the University Academic & Hostel Policy Advisor."""

from __future__ import annotations

import streamlit as st

from config import Settings, get_settings
from rag_pipeline import (
    NOT_FOUND_TEXT,
    ConfigurationError,
    LLMGenerationError,
    RAGPipeline,
)

st.set_page_config(
    page_title="University Academic & Hostel Policy Advisor",
    page_icon="📘",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading handbook vector index...")
def load_pipeline(similarity_threshold: float) -> tuple[RAGPipeline, str]:
    """Initialize and cache the RAG pipeline across Streamlit reruns."""
    base = get_settings()
    runtime_settings = Settings(
        llm_provider=base.llm_provider,
        llm_model=base.llm_model,
        llm_api_key=base.llm_api_key,
        llm_base_url=base.llm_base_url,
        llm_temperature=base.llm_temperature,
        llm_max_tokens=base.llm_max_tokens,
        embedding_model=base.embedding_model,
        pdf_path=base.pdf_path,
        chroma_persist_dir=base.chroma_persist_dir,
        chroma_collection_name=base.chroma_collection_name,
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        top_k=base.top_k,
        similarity_threshold=similarity_threshold,
    )
    pipeline = RAGPipeline(settings=runtime_settings)
    status = pipeline.ensure_ready()
    summary = f"{status.action.capitalize()} ({status.chunk_count} chunks)"
    return pipeline, summary


def main() -> None:
    st.title("University Academic & Hostel Policy Advisor")
    st.caption(
        "Answers are strictly grounded in "
        "`mirai_academic_and_hostel_handbook_50p.pdf`."
    )

    base_settings = get_settings()

    with st.sidebar:
        st.subheader("System Configuration")
        st.text(f"Provider: {base_settings.llm_provider}")
        st.text(f"Model: {base_settings.llm_model}")
        st.text(f"Embeddings: {base_settings.embedding_model.split('/')[-1]}")
        threshold = st.slider(
            "Retrieval similarity threshold",
            min_value=0.10,
            max_value=0.80,
            value=float(base_settings.similarity_threshold),
            step=0.01,
        )

    try:
        pipeline, index_summary = load_pipeline(threshold)
        with st.sidebar:
            st.success(f"ChromaDB: {index_summary}")
            if not base_settings.resolve_api_key():
                st.warning(
                    "No LLM API key detected in `.env`. "
                    "Set `LLM_API_KEY` to generate answers for matched policies."
                )
            if st.button("Clear chat history"):
                st.session_state["messages"] = []
                st.rerun()
    except FileNotFoundError as exc:
        st.error(f"Knowledge source missing: {exc}")
        return
    except Exception as exc:
        st.error(f"Failed to initialize RAG index: {exc}")
        return

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("is_not_found"):
                st.warning("Information not found in the policy handbook: `[not found]`")
            else:
                st.write(msg["content"])
                sources = msg.get("sources") or []
                if sources:
                    st.caption("Sources: " + ", ".join(sources))

    with st.form(key="question_form", clear_on_submit=True):
        question = st.text_input(
            "Ask a policy question",
            placeholder="e.g., I have 72% attendance this semester. How many marks will I receive?",
        )
        submitted = st.form_submit_button("Submit Question")

    if submitted:
        cleaned = question.strip()
        if not cleaned:
            st.warning("Please enter a question before submitting.")
            return

        st.session_state["messages"].append({"role": "user", "content": cleaned})
        with st.chat_message("user"):
            st.write(cleaned)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant handbook sections and generating answer..."):
                try:
                    details = pipeline.answer_with_details(cleaned)
                    res = details.result
                    ans_text = res["answer"]
                    src_ids = res["sources"]

                    chunk_pages = {
                        c.chunk_id: c.page_number for c in details.accepted_chunks
                    }
                    formatted_sources = [
                        f"{cid} (Page {chunk_pages[cid]})"
                        if cid in chunk_pages
                        else cid
                        for cid in src_ids
                    ]

                    if ans_text == NOT_FOUND_TEXT:
                        st.warning(
                            "Information not found in the policy handbook: `[not found]`"
                        )
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": NOT_FOUND_TEXT,
                                "sources": [],
                                "is_not_found": True,
                            }
                        )
                    else:
                        st.write(ans_text)
                        if formatted_sources:
                            st.caption("Sources: " + ", ".join(formatted_sources))
                        st.session_state["messages"].append(
                            {
                                "role": "assistant",
                                "content": ans_text,
                                "sources": formatted_sources,
                                "is_not_found": False,
                            }
                        )
                except ConfigurationError as exc:
                    st.error(f"Configuration error: {exc}")
                except LLMGenerationError as exc:
                    st.error(f"LLM API error: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error processing question: {exc}")


if __name__ == "__main__":
    main()
