# Technology Stack & Dependencies (`TECH_STACK.md`)

## 1. Programming Languages & Runtime

| Component | Details | Source / Evidence |
| --- | --- | --- |
| Primary Language | Python (`3.12.6` verified on host; `.devcontainer` specifies `python:3.12`) | `.devcontainer/devcontainer.json`, system Python check |
| Styling / Markup | Inline CSS inside `st.markdown(..., unsafe_allow_html=True)` | `app.py` lines 35–56 |
| Database Query Language | Raw SQLite SQL (`sqlite3`) | `database/db.py` |
| Configuration | `.env` via `python-dotenv` + Python `dataclass` | `config/settings.py`, `.env.example` |

---

## 2. Dependencies Audit (`requirements.txt` vs Actual Usage)

All packages below were verified as importable in the host Python `3.12.6` environment (note: the project's `.venv` is non-functional on this machine because it points to another Windows user's Python path).

| Layer | Package (`requirements.txt`) | Host Version | Actually Imported & Used? | Where Used |
| --- | --- | --- | --- | --- |
| **Frontend** | `streamlit>=1.40.0` | `1.64.0` | **Yes** | `app.py` (9-page UI, caching, streaming) |
| **Doc Processing** | `pymupdf>=1.25.0` | `2.2` (PyMuPDF package) | **Yes** | `document_processing/pdf_reader.py` (`import pymupdf as fitz`) |
| | `python-docx>=1.1.0` | `1.2.0` | **Yes** | `document_processing/docx_reader.py`, `features/notes_generator.py` |
| | `python-pptx>=1.0.0` | `1.0.2` | **Yes** | `document_processing/pptx_reader.py` |
| | `pandas>=2.2.0` | `3.0.3` | **Yes** | `document_processing/loader.py`, `app.py` |
| | `pillow>=10.0.0` | `12.2.0` | **Yes** | `document_processing/pdf_reader.py`, `ocr_processor.py` |
| | `pytesseract>=0.3.13` | `0.3.13` | **Conditional** | `document_processing/ocr_processor.py` (skipped if `tesseract.exe` absent; absent on this host) |
| | `rapidocr-onnxruntime>=1.4.0` | installed | **Yes** | `document_processing/ocr_processor.py` (active local OCR fallback) |
| | `reportlab>=4.2.0` | `5.0.1` | **Yes** | `features/notes_generator.py` (PDF export) |
| **NLP & Embeddings** | `nltk>=3.9.0` | `3.10.3` | **Partial** | `document_processing/text_cleaner.py` (NLTK corpora `punkt`, `punkt_tab`, `stopwords` not downloaded on host; falls back gracefully) |
| | `spacy>=3.8.0` | `3.8.18` | **Partial / Minimal** | `document_processing/text_cleaner.py` (`en_core_web_sm` not installed on host; `extract_keywords` defaults to `use_spacy=False` in `rag/chunking.py`) |
| | `sentence-transformers>=3.3.0` | `6.0.0` | **Yes** | `rag/embeddings.py` (`sentence-transformers/all-MiniLM-L6-v2`) |
| | `rank-bm25>=0.2.2` | installed | **Yes** | `rag/retriever.py` (`BM25Okapi`) |
| **Vector DB & RAG** | `faiss-cpu>=1.9.0` | `1.16.0` | **Yes** | `rag/vector_store.py` (`faiss.IndexFlatIP`) |
| | `chromadb>=0.6.0` | `1.5.9` | **NO (Unused)** | Listed in `requirements.txt` only; never imported anywhere |
| | `langchain>=0.3.0` | `1.4.0` | **NO (Unused)** | Listed in `requirements.txt` only; never imported |
| | `langchain-community>=0.3.0` | installed | **NO (Unused)** | Listed in `requirements.txt` only; never imported |
| | `langchain-text-splitters>=0.3.0` | installed | **Yes** | `rag/chunking.py` (`RecursiveCharacterTextSplitter`) |
| | `langchain-ollama>=0.2.0` | `1.2.0` | **NO (Unused)** | Listed in `requirements.txt` only; never imported |
| | `ollama>=0.4.0` | installed | **Yes** | `rag/llm.py` (`ollama.Client`) |
| **Visualization** | `matplotlib>=3.9.0` | `3.10.9` | **Yes** | `app.py` (Quiz breakdown horizontal bar chart) |
| | `plotly>=5.24.0` | `7.1.0` | **Yes** | `app.py` (Home Dashboard bar & line charts) |
| **Utilities & Test** | `python-dotenv>=1.0.0` | installed | **Yes** | `config/settings.py` |
| | `pytest>=8.3.0` | `9.1.1` | **Yes** | `tests/` |

### Notable Missing vs Extra Environment Packages
- **Voice packages:** `SpeechRecognition` (`3.17.0`) and `streamlit_mic_recorder` (`0.0.8`) exist in the host Python's global `site-packages` (likely from other projects on the machine), **but are NOT in `requirements.txt` and NOT imported anywhere** in this repository.
- **GPU PyTorch:** Host has `torch 2.6.0+cu124` installed; `rag/embeddings.py` automatically uses `"cuda"` if available, else `"cpu"`.
- **External Binaries:**
  - **Ollama daemon:** Installed and running on host (`0.40.19` CLI) with `phi4:14b` (9.1 GB), `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M` (5.0 GB), and `qwen3-embedding:4b` (2.5 GB).
  - **Tesseract OCR:** Not installed (`settings.tesseract_cmd == ""`), so RapidOCR handles OCR.

---

## 3. Environment Variables (Names Only)

Defined in `.env.example` and read in `config/settings.py`:

- **Ollama LLM:** `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TEMPERATURE`, `OLLAMA_NUM_CTX`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_TIMEOUT_SEC`
- **Embeddings & Vector Store:** `EMBEDDING_MODEL`, `VECTOR_BACKEND` *(note: `VECTOR_BACKEND` is read into `Settings` but never branched on in code)*
- **Chunking & Retrieval:** `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `SIMILARITY_THRESHOLD`, `USE_HYBRID_SEARCH`, `HYBRID_SEMANTIC_WEIGHT`, `MAX_CONTEXT_CHARS`
- **Upload & Privacy:** `MAX_FILE_SIZE_MB`, `STORE_RAW_UPLOADS`, `MAX_HISTORY_TURNS`
- **OCR:** `TESSERACT_CMD`, `OCR_MIN_TEXT_CHARS`, `OCR_DPI`

> **Note:** No `.env` file currently exists in `d:\suday rag nlp`; all defaults come from `config/settings.py`. Notice two configuration mismatches between `.env.example`/docs and `config/settings.py`:
> 1. `MAX_FILE_SIZE_MB`: `.env.example` sets `200`, while `config/settings.py` defaults to `50`.
> 2. `OLLAMA_NUM_CTX`: `config/settings.py` and `.env.example` set `2048`, while `README.md` and `documentation/PROJECT_REPORT.md` state `4096`.
