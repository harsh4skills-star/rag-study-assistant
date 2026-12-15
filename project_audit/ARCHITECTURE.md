# System Architecture (`ARCHITECTURE.md`)

## 1. Complete Project Directory Tree

*(Excluding `.venv`, `__pycache__`, and `.pytest_cache` internals)*

```text
d:\suday rag nlp\
├── .devcontainer\
│   └── devcontainer.json               # VS Code Python 3.12 devcontainer config
├── .env.example                        # Template environment variables (no .env active)
├── README.md                           # Project overview & quickstart
├── requirements.txt                    # Python dependencies
├── app.py                              # Main Streamlit entry point & 9-page UI (836 lines)
├── config\
│   ├── __init__.py
│   └── settings.py                     # Central Settings dataclass, .env loader, Tesseract auto-detect
├── data\
│   ├── study_assistant.db              # SQLite database (4 doc rows, 1 default user, 0 chat/quiz)
│   ├── uploads\                        # 18 leftover test upload files (PDF, DOCX, PPTX, TXT, CSV)
│   └── vector_store\
│       ├── chunks_meta.json            # 729 serialized chunk texts + metadata (831 KB)
│       └── faiss.index                 # Binary FAISS IndexFlatIP vectors (1.12 MB)
├── database\
│   ├── __init__.py
│   ├── db.py                           # DatabaseManager (SQLite CRUD for 5 tables)
│   └── models.py                       # Dataclasses: DocumentRecord, ChatMessageRecord, QuizResultRecord, LearningActivityRecord
├── document_processing\
│   ├── __init__.py
│   ├── docx_reader.py                  # python-docx extractor (headings, tables, page breaks)
│   ├── loader.py                       # Unified file extension dispatcher + TXT/CSV readers
│   ├── ocr_processor.py                # Tesseract OCR + RapidOCR ONNX fallback
│   ├── pdf_reader.py                   # PyMuPDF page text + heading inference + OCR fallback
│   ├── pptx_reader.py                  # python-pptx slide text, tables & speaker notes extractor
│   └── text_cleaner.py                 # NFKC cleaning, de-hyphenation, NLTK/spaCy/regex sentence split & keywords
├── documentation\
│   ├── DEVELOPER_DOCUMENTATION.md
│   ├── evaluation_metrics.png
│   ├── INSTALLATION_GUIDE.md
│   ├── Project_Presentation.pptx
│   ├── PROJECT_REPORT.md
│   ├── system_architecture.png
│   └── USER_MANUAL.md
├── features\
│   ├── __init__.py
│   ├── chat.py                         # StudyChatService + QUICK_STUDY_PROMPTS + SQLite history
│   ├── mcq_generator.py                # MCQGenerator + JSON parsing + deterministic fallback
│   ├── notes_generator.py              # NotesGenerator (6 styles) + DOCX/PDF ReportLab export
│   ├── quiz.py                         # QuizEngine evaluation + grading + SQLite persistence
│   ├── summarizer.py                   # DocumentSummarizer (implemented, NOT wired in app.py)
│   └── viva_generator.py               # VivaGenerator (4 tiers + mixed) + extractive fallback
├── outputs\
│   └── RAG_STUDY_ASSISTANT.zip         # Archived bundle of the project (963 KB)
├── rag\
│   ├── __init__.py
│   ├── chunking.py                     # Sentence-preserving overlapping chunker + metadata
│   ├── embeddings.py                   # SentenceTransformer all-MiniLM-L6-v2 wrapper (384-d)
│   ├── llm.py                          # OllamaLLMClient (health check, model resolution, streaming)
│   ├── pipeline.py                     # RAGPipeline (ingestion, deletion, _prepare_qa, streaming QA)
│   ├── retriever.py                    # HybridRetriever (FAISS + BM25Okapi, Jaccard dedup, query rewrite)
│   └── vector_store.py                 # FaissVectorStore (IndexFlatIP + chunks_meta.json persistence)
├── tests\
│   ├── __init__.py
│   ├── evaluate_live_rag.py            # End-to-end live Ollama benchmark script
│   ├── test_chat.py                    # Chat, citations, Hindi, Notes, MCQ, Quiz, Viva, deletion tests
│   ├── test_document_processing.py     # Extraction, OCR, NLP cleaning, injection/file validator tests
│   └── test_retrieval.py               # Chunking, embeddings, FAISS filtering, Recall@3/MRR benchmark
└── utils\
    ├── __init__.py
    ├── citations.py                    # Citation dataclass, deduplicated builder, Markdown formatter
    ├── helpers.py                      # File size formatting, SHA-256, Hindi detection, JSON extraction
    └── validators.py                   # Filename sanitization, upload validation, prompt-injection filters
```

---

## 2. Application Entry Point & Frontend Architecture

- **Entry Point:** `app.py` (executed via `streamlit run app.py`).
- **Architecture Pattern:** Monolithic Streamlit script with `@st.cache_resource` service initialization (`get_core_services()`) and `@st.cache_data(ttl=10..120)` wrappers for SQLite reads, Ollama health checks, and DOCX/PDF export generation.
- **Navigation:** Sidebar `st.radio` switching between 9 pages:
  1. `Home Dashboard`
  2. `Document Upload & Status`
  3. `Intelligent Chat`
  4. `Notes Generator`
  5. `MCQ Generator`
  6. `Quiz Interface`
  7. `Viva Preparation`
  8. `Document Library`
  9. `Settings`
- **State Management:** Uses `st.session_state` for runtime retrieval/LLM settings (`selected_model`, `language`, `top_k`, `use_hybrid`, `sim_threshold`, `chunk_size`, `chunk_overlap`, `num_ctx`, `max_context_chars`), active quiz state, and generated outputs. On every rerun, `app.py` lines 185–190 overwrite properties on the shared global `settings` singleton.

---

## 3. Backend Architecture & API Endpoints

- **No Separate REST API / Web Server:** There is **no FastAPI, Flask, or Express backend**. Despite `Flask` appearing in the host's global Python packages, the application itself is pure Streamlit (`app.py` directly calls Python service classes in `rag/`, `features/`, and `database/` in the same process).
- **External Local HTTP Endpoint Consumed:** `rag/llm.py` communicates over local HTTP (`http://localhost:11434` by default) via the official `ollama` Python SDK (`ollama.Client.list()` and `ollama.Client.chat(stream=...)`).

### Core Data Flow

```mermaid
flowchart TD
    UI["Streamlit UI (app.py)"] -->|"Upload file bytes"| VAL["validate_uploaded_file & sanitize_filename"]
    VAL -->|"SHA-256 dedup check"| DB[("SQLite: data/study_assistant.db")]
    VAL -->|"load_document()"| EXT["Extractors: PyMuPDF / python-docx / python-pptx / pandas / RapidOCR"]
    EXT -->|"clean_extracted_text()"| CHK["chunk_extracted_document()"]
    CHK -->|"EmbeddingModel (all-MiniLM-L6-v2)"| VS[("FAISS IndexFlatIP + chunks_meta.json")]

    UI -->|"Question / Notes / MCQ / Viva"| RET["HybridRetriever (FAISS cosine + BM25Okapi)"]
    VS --> RET
    RET -->|"Chat checks is_relevant >= threshold"| LLM["OllamaLLMClient (localhost:11434)"]
    LLM -->|"Streaming / JSON response"| UI
    UI -->|"Persist chat, quiz, activity"| DB
```

---

## 4. Database & Data Storage

- **Relational Metadata Store (`database/db.py`):** SQLite file at `data/study_assistant.db` using per-operation connections (`timeout=30.0`) with 5 tables:
  1. `users`: `user_id` (PK), `display_name`, `preferred_language`, `created_at` (seeded with `"default_student"`).
  2. `documents`: `doc_id` (PK), `user_id`, `file_name`, `file_type`, `file_size`, `file_hash`, `num_pages`, `chunk_count`, `extraction_status`, `processing_status`, `ocr_used`, `error_message`, `created_at`.
  3. `chat_history`: `id` (PK), `user_id`, `session_id`, `role`, `message`, `citations_json`, `language`, `doc_filter`, `created_at`.
  4. `quiz_results`: `id` (PK), `user_id`, `topic`, `difficulty`, `total_questions`, `correct_answers`, `score_percent`, `details_json`, `created_at`.
  5. `learning_history`: `id` (PK), `user_id`, `activity_type`, `title`, `metadata_json`, `created_at`.
- **Vector & Chunk Store (`rag/vector_store.py`):**
  - `data/vector_store/faiss.index`: Binary FAISS `IndexFlatIP` index storing 384-d float32 L2-normalized vectors.
  - `data/vector_store/chunks_meta.json`: Full chunk text and metadata (`chunk_id`, `doc_id`, `doc_name`, `file_type`, `page_number`, `heading`, `chunk_index`, `ocr_used`, `keywords`) stored in JSON.
- **Raw Uploads (`data/uploads/`):** Controlled by `STORE_RAW_UPLOADS` (default `false`), though 18 leftover test upload files exist in `data/uploads/`.

---

## 5. Authentication Implementation

**None.** There is no login, registration, password hashing, token/session auth, or role-based access control. Every database query defaults to `user_id = "default_student"`.

---

## 6. Commands to Run & Test the Application

*(On this host, use system `python` rather than the broken `.venv`)*

```powershell
# 1. Start the Streamlit application
python -m streamlit run app.py

# 2. Run automated unit/integration tests
python -m pytest -v

# 3. Run only document processing & OCR tests (works completely offline)
python -m pytest tests/test_document_processing.py -v

# 4. Run live Ollama end-to-end benchmark (requires Ollama + all-MiniLM-L6-v2 cached)
python tests/evaluate_live_rag.py
```
