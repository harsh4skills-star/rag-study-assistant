# Project Overview (`PROJECT_OVERVIEW.md`)

> **Audit Note on Project Naming & Scope:** You referred to this project as **EDUJARVIS** and asked to evaluate features including a Study Planner, Doubt Solver, Voice Assistant, and User Accounts. Based on direct inspection of every file in `d:\suday rag nlp`, the existing codebase is titled **"AI-Powered Document Understanding & Learning Assistant (RAG + NLP)"** / **"RAG Study Assistant"** (see `app.py`, `README.md`, and `documentation/PROJECT_REPORT.md`). There are no references to `EDUJARVIS` in the source code, and several requested features (voice assistant, study planner, user authentication/accounts) are not implemented yet. This report documents strictly what exists in the repository today.

---

## 1. What the Application Does

The application is a **local-first, single-user Streamlit web application** for document-grounded studying. A student uploads study files (`.pdf`, `.docx`, `.pptx`, `.txt`, `.csv`, or images `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`), which are extracted (with OCR fallback for scanned PDFs/images), cleaned, chunked into sentence-preserving passages, embedded into 384-dimensional vectors, and indexed in a local **FAISS** vector store alongside **SQLite** metadata.

Once documents are indexed, the student can:
- **Chat with their documents** (`Intelligent Chat`) using hybrid semantic + BM25 search, strict grounding prompts, relevance-threshold gating (refusing out-of-scope questions), and expandable page-level citations.
- **Generate structured study notes** (`Notes Generator`) in 6 styles (*Short Notes*, *Detailed Notes*, *Chapter Summaries*, *Important Definitions*, *Key Concepts*, *Exam-Oriented Notes*) and download them as **DOCX** or **PDF**.
- **Generate MCQs** (`MCQ Generator`) at *Easy*, *Medium*, or *Hard* difficulty with 4 options, answers, explanations, and source references.
- **Take interactive scored quizzes** (`Quiz Interface`) with score calculation, Matplotlib breakdown charts, and SQLite score persistence.
- **Generate oral exam / viva-voce questions** (`Viva Preparation`) across *Basic*, *Intermediate*, *Advanced*, *Technical*, or *Mixed* tiers.
- **Monitor analytics & manage files** via `Home Dashboard` (Plotly charts, quiz trend, learning activity) and `Document Library` (delete documents from SQLite + FAISS).

A `DocumentSummarizer` class also exists in `features/summarizer.py` for whole-document/topic summarization, though it is currently **not wired to any UI page** in `app.py`.

---

## 2. Main Purpose and Target Users

- **Main Purpose:** Transform heterogeneous digital and scanned study materials into an offline-capable, citation-backed interactive learning workspace without relying on paid cloud LLM APIs or leaking student notes to external servers.
- **Target Users:** College/university students and self-learners (particularly in India, given built-in English and Hindi Devanagari support and sample syllabus PDFs like `MCS-201.pdf` and `IF.pdf` already present in SQLite).

---

## 3. Technologies and Programming Languages Used

- **Programming Language:** **Python** (tested on Python 3.12.6; project `.devcontainer` targets Python 3.12).
- **Frontend UI & Visualization:** Streamlit (`1.64.0`), Plotly (`7.1.0`), Matplotlib (`3.10.9`), Pandas (`3.0.3`).
- **AI / RAG / NLP:**
  - Local LLM runtime via **Ollama** (`ollama` Python client)
  - Embeddings via **Sentence-Transformers** (`sentence-transformers/all-MiniLM-L6-v2`, PyTorch)
  - Dense Vector Index via **FAISS** (`faiss-cpu`, `IndexFlatIP`)
  - Lexical Retrieval via **BM25** (`rank-bm25`, `BM25Okapi`)
  - Text Splitting & NLP via `langchain-text-splitters`, `nltk`, `spacy`
- **Document Extraction & OCR:** PyMuPDF (`pymupdf`), `python-docx`, `python-pptx`, `pandas`, `Pillow`, `pytesseract`, `rapidocr-onnxruntime`.
- **Export & Persistence:** SQLite (`sqlite3`), `reportlab` (PDF export), `python-docx` (DOCX export).

*(See [TECH_STACK.md](TECH_STACK.md) for the complete dependency audit, including unused packages listed in `requirements.txt`.)*

---

## 4. Current Development Stage

**Stage: Working Local Prototype / Academic MVP (Single-User Desktop Tool)**

- **What is solid:** The core local RAG pipeline (multi-format ingestion, OCR fallback, chunking, FAISS + BM25 hybrid retrieval, citation tracking, SQLite persistence, and Ollama streaming with extractive offline fallbacks) is genuinely implemented and cleanly modularized.
- **What is incomplete or environment-dependent:**
  - Designed exclusively for **single-user local execution** (`user_id = "default_student"` hardcoded; no authentication, no multi-tenancy, global mutable `settings` singleton).
  - Several **EDUJARVIS** target features (Voice Assistant, Study Planner, User Accounts/Auth, dedicated Doubt Solver, UI wiring for `DocumentSummarizer`) do not exist in the codebase yet.
  - The workspace `.venv` is broken on this machine (bound to `C:\Users\eastd\AppData\Local\Programs\Python\Python312\python.exe`), and required local model/NLP caches (`all-MiniLM-L6-v2`, `en_core_web_sm`, NLTK `punkt`/`stopwords`, `llmgpu:latest`) are not pre-installed on this user profile.
  - 7 of 14 pytest tests fail in an offline environment without `all-MiniLM-L6-v2` cached locally, though all 7 document-processing/OCR/security tests pass.
