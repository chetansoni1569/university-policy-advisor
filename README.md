# University Academic & Hostel Policy Advisor

A strictly PDF-grounded Retrieval-Augmented Generation (RAG) application that answers student questions about **Mirai School of Technology** academic and hostel policies exclusively from `mirai_academic_and_hostel_handbook_50p.pdf`.

---

## 1. Problem Statement

University policy handbooks contain critical quantitative rules (attendance weightage, debarment thresholds, medical leave submission windows, club approval workflows, and fee penalties) embedded across multi-page documents. Standard LLMs risk hallucinating external university rules or plausible-sounding numbers when policies are absent. This project builds a strict RAG system that:

- Retrieves relevant policy excerpts exclusively from the official 50-page PDF handbook.
- Enforces strict grounding via similarity thresholds, prompt constraints, source-ID validation, and numeric grounding checks.
- Returns exact `[not found]` with `sources: []` whenever the requested information is unavailable in the handbook.

---

## 2. Technologies Used

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.13 (3.11+ compatible) |
| **UI Framework** | Streamlit (`streamlit>=1.39.0`) |
| **PDF Extraction** | PyMuPDF (`pymupdf>=1.24.0`) |
| **Embeddings** | Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim) |
| **Vector Database** | ChromaDB (`chromadb>=0.5.0`, persistent local cosine index) |
| **LLM Provider** | Google Gemini (`google-genai`, `gemini-3.5-flash-lite`) — configurable for OpenAI / OpenAI-compatible |
| **Configuration** | `python-dotenv` via `.env` |
| **Testing** | `pytest` + `streamlit.testing.v1.AppTest` |

---

## 3. RAG Architecture

```mermaid
flowchart TD
    A["mirai_academic_and_hostel_handbook_50p.pdf (50 pages)"] --> B["pdf_processor.py (PyMuPDF page extraction + page-aware chunking)"]
    B --> C["embeddings.py (all-MiniLM-L6-v2, L2-normalized 384-d vectors)"]
    C --> D["vector_store.py (ChromaDB PersistentClient in vectorstore/)"]
    Q["Student Question"] --> E["Embed Query"]
    E --> D
    D --> F["Similarity Threshold Gate (>= 0.43)"]
    F -- "No chunks pass" --> NF["{'answer': '[not found]', 'sources': []}"]
    F -- "Chunks pass" --> G["rag_pipeline.py (Gemini API, temperature=0.0, JSON output)"]
    G --> H["Application Validators (Refusal check, Source-ID whitelist, Numeric grounding)"]
    H -- "Invalid / unsupported" --> NF
    H -- "Verified" --> OK["{'answer': '<grounded answer>', 'sources': ['page_X_chunk_Y']}"]
```

### Project Structure

```text
university-policy-advisor/
├── app.py                        # Streamlit chat UI
├── config.py                     # Environment-driven Settings dataclass
├── pdf_processor.py              # PyMuPDF extraction & deterministic page-aware chunking
├── embeddings.py                 # Cached SentenceTransformer wrapper
├── vector_store.py               # Persistent ChromaDB collection + fingerprint rebuild logic
├── rag_pipeline.py               # Retrieval gate, LLM clients, validators, and answer(question)
├── evaluate_assessment.py        # CLI runner for Q1–Q5 assessment verification
├── pytest.ini
├── requirements.txt
├── .env.example
├── .gitignore
├── data/                         # Place mirai_academic_and_hostel_handbook_50p.pdf here locally
├── vectorstore/                  # Local persistent ChromaDB storage (gitignored)
└── tests/
    ├── test_ingestion.py
    ├── test_retrieval.py
    ├── test_answer.py
    └── test_assessment_questions.py
```

---

## 4. Complete Workflow Explanation

### PDF Ingestion (`pdf_processor.py`)
- Opens the 50-page PDF page by page with PyMuPDF (`pymupdf.open`), preserving 1-indexed `page_number`.
- Tracks `IngestionReport` diagnostics (`total_pages=50`, `processed_pages=50`, `empty_pages=[]`, `failed_pages={}`).
- Detects section/module headings (`SECTION ...:` / `CHAPTER ... | MODULE ...:`) and never mixes text across page boundaries.

### Chunking Strategy and Overlap
- After inspecting the PDF structure, policy sections such as `SECTION 3.4` (Page 7), `SECTION 7.1` (Page 24), and `SECTION 10.2` (Page 38) span roughly 850–1,100 characters including their page headers.
- Default configuration uses **`CHUNK_SIZE=950`** characters and **`CHUNK_OVERLAP=150`** characters aligned on line boundaries:
  - Keeps complete policy clauses (e.g., medical leave 7-day rule + late-submission consequences on Page 24, and club 40% threshold + Faculty Coordinator workflow on Page 38) together in `page_24_chunk_1` and `page_38_chunk_1`.
  - Produces **100** deterministic, unique chunks across all 50 pages with metadata:
    ```json
    {
      "page_number": 7,
      "chunk_id": "page_7_chunk_1",
      "source": "mirai_academic_and_hostel_handbook_50p.pdf",
      "section_heading": "SECTION 3.4: STANDARD ATTENDANCE EVALUATION & DEBARMENT POLICY"
    }
    ```

### Embedding Generation & ChromaDB Persistence (`embeddings.py`, `vector_store.py`)
- Generates L2-normalized 384-dimensional embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
- Stores documents, embeddings, and metadata in a persistent ChromaDB collection (`mirai_policy_handbook`) using cosine distance (`hnsw:space: cosine`).
- Computes a SHA-256 `ingestion_fingerprint` from `(pdf_sha256 | embedding_model | chunk_size | chunk_overlap)`.
- On application restart, if the collection exists and its fingerprint matches, ChromaDB **reloads** the existing 100 chunks immediately (`Index status: reloaded`) without regenerating embeddings. It rebuilds cleanly only when the source PDF or ingestion settings change.

### Retrieval, Strict Grounding & `[not found]` Handling (`rag_pipeline.py`)
1. Blank/whitespace questions return `{"answer": "[not found]", "sources": []}` immediately.
2. Top `TOP_K=4` chunks are retrieved from ChromaDB and filtered by `SIMILARITY_THRESHOLD=0.43` (`similarity = 1 - cosine_distance`).
3. If no retrieved chunks pass the threshold, the pipeline returns `{"answer": "[not found]", "sources": []}` without calling the LLM.
4. Accepted chunks are passed to the configured LLM (`temperature=0.0`, JSON output) with strict grounding instructions prohibiting external knowledge, extrapolation, or reliance on generic boilerplate pages.
5. **Application-level validators** verify the LLM response before returning:
   - **Refusal normalization**: Any `[not found]` or refusal phrasing normalizes strictly to `{"answer": "[not found]", "sources": []}`.
   - **Source-ID whitelist**: Removes any source ID not present in the retrieved `accepted_chunks`; rejects answers with zero valid sources.
   - **Numeric grounding check**: Verifies every numeric token in the generated answer appears in the cited PDF excerpts or the user question; rejects fabricated numbers with `[not found]`.

### Source Reference Implementation
Every successful call to `answer(question: str) -> dict` returns exact deterministic chunk IDs (e.g., `["page_7_chunk_1", "page_7_chunk_2"]`), and the Streamlit UI renders both the chunk ID and its corresponding PDF page number (`page_7_chunk_1 (Page 7)`).

---

## 5. Installation & Environment Configuration

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Place the source PDF** (excluded from GitHub per its confidentiality notice):
   ```text
   data/mirai_academic_and_hostel_handbook_50p.pdf
   ```
3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your API key:
   ```env
   LLM_PROVIDER=gemini
   LLM_MODEL=gemini-3.5-flash-lite
   LLM_API_KEY=your_api_key_here
   ```

---

## 6. How to Run

- **Run Streamlit UI**:
  ```bash
  streamlit run app.py
  ```
- **Run the 5 Assessment Questions via `answer()`**:
  ```bash
  python3 evaluate_assessment.py
  ```
- **Run the Test Suite**:
  ```bash
  pytest -v
  ```

---

## 7. Assessment Questions (Q1–Q5): Expected vs. Actual Generated Outputs

Executed live via `python3 evaluate_assessment.py` with `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`, `Index status: reloaded | Collection: mirai_policy_handbook | Chunks: 100`.

| ID | Question | Expected Answer Summary | Actual Generated Output (`answer()`) | Sources |
| :--- | :--- | :--- | :--- | :--- |
| **Q1** | I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination? | 4 attendance marks; not eligible for the final examination because 72% is below the mandatory 75% threshold; mention approved medical exemption buffer (up to 15%) only as stated in PDF. | *"A student with 72% attendance receives 4 marks in the attendance evaluation tier, but because 72% is below the mandatory 75% eligibility threshold, the student is strictly debarred (not eligible) from appearing in the Final Exam for that subject unless condoned via an approved medical exemption buffer (up to 15%)."* | `["page_7_chunk_1", "page_7_chunk_2"]` (Page 7) |
| **Q2** | Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period? | Within 7 days of recovery. Late documents are not accepted; absence treated as unauthorized with zero attendance relaxation. | *"All supporting documents for Medical Leave must be submitted to the Campus Manager within 7 days of recovery (counted from the last day of illness or treatment). If submitted after this period, requests will not be accepted under any circumstances, and the absence will be treated as a regular unauthorized absence counting against the student's attendance percentage with zero relaxation granted."* | `["page_24_chunk_1"]` (Page 24) |
| **Q3** | What is the monthly subscription fee for using the campus swimming pool and indoor squash court? | `[not found]` | `[not found]` *(top retrieved similarity: `0.3489 < 0.43` threshold)* | `[]` |
| **Q4** | What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first? | At least 40% batch-student support; designated Faculty Coordinator reviews the proposal first. | *"To propose a new student club, students must demonstrate verifiable support from at least 40% of the total batch students. The formal proposal and budget must be submitted to the designated Faculty Coordinator for initial review and feasibility approval first."* | `["page_38_chunk_1"]` (Page 38) |
| **Q5** | What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network? | `[not found]` | `[not found]` *(top retrieved similarity: `0.4148 < 0.43` threshold)* | `[]` |

---

## 8. Testing & UI Verification Results

### Automated Test Suite (`pytest -v`)
All **18 tests passed** (`18 passed in 12.35s`), including live Gemini API end-to-end execution:

- `tests/test_ingestion.py` (6 passed): 50-page extraction, 0 empty/failed pages, deterministic chunk IDs & page metadata, policy clause preservation, missing/corrupt PDF errors, invalid overlap validation.
- `tests/test_retrieval.py` (3 passed): 384-d unit-normalized embeddings, ChromaDB persistence reload vs. config-change rebuild, semantic retrieval & threshold rejection for Q1–Q5.
- `tests/test_answer.py` (7 passed): Empty queries, irrelevant queries rejected without LLM calls, missing API key `ConfigurationError`, fabricated source-ID rejection, hallucinated number rejection, boilerplate refusal normalization, `answer()` dict schema.
- `tests/test_assessment_questions.py` (2 passed): Real retrieval + stubbed LLM validation, plus live Gemini API `test_assessment_questions_live_e2e`.

### Streamlit UI Verification
- Launched `streamlit run app.py` on `http://localhost:8501` and verified the interactive UI end-to-end via `streamlit.testing.v1.AppTest`:
  - Sidebar reports `ChromaDB: Reloaded (100 chunks)`.
  - Submitting **Q1** rendered the grounded answer and caption `Sources: page_7_chunk_1 (Page 7), page_7_chunk_2 (Page 7)`.
  - Submitting **Q3** rendered the warning `Information not found in the policy handbook: [not found]` with no sources.
- *(Note: A live Chrome browser screenshot was not captured automatically because Chrome DevTools remote debugging was not enabled in the host environment.)*
