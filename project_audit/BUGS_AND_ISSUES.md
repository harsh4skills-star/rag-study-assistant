# Bugs, Security, Code Quality, and Test Results (`BUGS_AND_ISSUES.md`)

## 1. Live Test & Execution Results

### A. Automated Test Suite (`python -m pytest -v`)
- **Result:** **7 PASSED, 7 FAILED** (14 total test functions collected; `1` PyMuPDF `fitz` deprecation warning).
  - `tests/test_document_processing.py`: **7/7 PASSED** (`10.66s` standalone). Verified PDF, DOCX, PPTX, TXT, CSV extraction, OCR on images & scanned PDFs (via RapidOCR), NLP cleaning, prompt-injection sanitization, file extension validation, and corrupt/empty file handling.
  - `tests/test_retrieval.py`: **0/4 PASSED (4 FAILED)** — `RuntimeError` / `getaddrinfo failed` trying to download `sentence-transformers/all-MiniLM-L6-v2` from `huggingface.co` (model not cached in `C:\Users\IndiaAI Data Lab\.cache\huggingface`, and sandbox blocks network access).
  - `tests/test_chat.py`: **0/3 PASSED (3 FAILED)** — Same root cause (`all-MiniLM-L6-v2` not cached locally).
- **Note on Documentation Discrepancy:** `documentation/PROJECT_REPORT.md` states "11/11 tests passed", whereas the codebase actually contains **14** test functions.

### B. Environment & Dependency Checks
- **Broken `.venv`:** `d:\suday rag nlp\.venv\Scripts\python.exe` fails immediately (`No Python at 'C:\Users\eastd\AppData\Local\Programs\Python\Python312\python.exe'`). System `python` (`3.12.6`) must be used instead.
- **Missing Local NLP/OCR Assets on Host:**
  - `spacy` model `en_core_web_sm`: **Not installed** (`spacy.util.is_package('en_core_web_sm') == False`).
  - NLTK `punkt`, `punkt_tab`, `stopwords`: **Not downloaded** locally; runtime emits `[nltk_data] Error loading ...` warnings and falls back to regex/hardcoded stopwords.
  - Tesseract OCR binary: **Not installed** (`settings.tesseract_cmd == ""`), so RapidOCR handles OCR.
  - HuggingFace cache: **Absent** (`~/.cache/huggingface` does not exist on this user profile).
  - `.env` file: **Missing** (only `.env.example` exists).

### C. Streamlit Startup & Backend Connectivity
- **Streamlit HTTP Check (`BypassSandbox: true`, port `8599`):**
  - `http://127.0.0.1:8599/_stcore/health` -> **HTTP 200** (`ok`)
  - `http://127.0.0.1:8599` -> **HTTP 200** (`7,260` bytes)
  - Note: Inside the sandbox without `BypassSandbox: true`, socket binding fails (`WinError 10013`) and Streamlit attempts to access `~\.streamlit\credentials.toml` (`PermissionError`).
- **Ollama Connectivity (`BypassSandbox: true`):**
  - `OllamaLLMClient.is_available()` -> **`True`**
  - Installed models: `['phi4:14b', 'hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M', 'qwen3-embedding:4b']`
  - Configured default `llmgpu:latest` is **absent**, so `resolve_active_model()` resolves to **`phi4:14b`**.
- **Feature Execution Against Existing 729-Chunk Index (`use_llm=False`):**
  - `NotesGenerator`: Generated 2,527 chars with 7 citations; exported valid PDF (`27,148` bytes) and DOCX (`38,454` bytes).
  - `MCQGenerator` fallback: Generated 3 MCQs.
  - `QuizEngine`: Evaluated answers (`33.33%`, `Requires Focused Revision`).
  - `VivaGenerator` fallback: Generated 2 items.
  - `DocumentSummarizer`: Generated 2,626 chars (`is_grounded=True`).

---

## 2. Functional Bugs & Incomplete Workflows

1. **Orphaned `DocumentSummarizer` (`app.py` / `features/summarizer.py`):**
   - `DocumentSummarizer` is instantiated in `get_core_services()` (`app.py` line 65) and stored in `summarizer`, **but never called anywhere in `app.py`**. There is no UI button or page for document summarization.
2. **Generators Bypass Relevance Gate (`features/notes_generator.py`, `mcq_generator.py`, `viva_generator.py`):**
   - Unlike `RAGPipeline._prepare_qa()`, none of the 3 generators inspect `retrieval["is_relevant"]`. Searching for an absent topic still feeds low-relevance chunks into the LLM and generates off-topic content.
3. **Stuck/Orphaned Document States in SQLite (`data/study_assistant.db`):**
   - `documents` table contains 3 rows for `IF.pdf`: one `"Processing"` (`0` chunks), one `"Failed"` (`0` chunks), and one `"Indexed"` (`722` chunks). Because each upload creates a new `doc_id` and `get_document_by_hash` only deduplicates `"Indexed"` rows, failed/interrupted runs permanently pollute `Home Dashboard` and `Document Library` (no "Retry" or cleanup exists, though individual rows can be deleted from `Document Library`).
4. **Orphaned Test Files in `data/uploads/`:**
   - 18 files (`physics_scan.pdf`, `biology.pdf`, `os_notes.docx`, `dbms_slides.pptx`, `python_cs.txt`, `ports.csv`, each duplicated 3x) sit in `data/uploads/` even though `STORE_RAW_UPLOADS` defaults to `false` and none of them exist in `study_assistant.db`.
5. **Streaming Mid-Stream Orphaned User Messages (`features/chat.py`):**
   - `prepare_stream_ask()` inserts the user message into `chat_history` *before* streaming starts (`lines 114–123`) and inserts the assistant reply only *after* the generator finishes (`lines 142–152`). Refreshing or interrupting mid-stream leaves an unanswered user message in SQLite.
6. **Stale Sidebar Model Selection (`app.py` lines 151–152, 223–225):**
   - If Ollama starts *after* the Streamlit session opens, clicking `🔄 Refresh` clears `get_ollama_status` cache, **but `st.session_state["selected_model"]` remains stuck on the offline fallback `llmgpu:latest`** until manually changed in `Settings`.
7. **Quiz Widget Key Collision (`app.py` line 672):**
   - `st.radio(..., key=f"quiz_ans_{idx}")` reuses identical keys across quizzes, risking stale pre-selected radio state if a new quiz is loaded without full reset.
8. **Weak Offline MCQ Fallback (`features/mcq_generator.py` lines 190–194):**
   - `_fallback_mcqs()` uses transparent dummy distractors (`"It ignores all source metadata and relies exclusively on random guessing."`), making offline MCQs non-educational.
9. **Hindi Cross-Lingual Retrieval & OCR Gaps:**
   - `all-MiniLM-L6-v2` is English-centric; Hindi queries against English notes suffer low cosine similarity.
   - `ocr_processor.py` line 51 hardcodes `lang="eng"` for Tesseract.
   - ReportLab PDF export lacks HarfBuzz Indic glyph shaping for Devanagari conjuncts/matras.

---

## 3. Security & Code Quality Audit

### Security Findings
- **API Keys & Secrets:** **Clean.** No hardcoded API keys or secrets exist anywhere in the codebase; `.env` is absent and `.env.example` contains only local config variables.
- **HTML / XSS Injection in Citations (`app.py` lines 485–488, 519–522) — HIGH if multi-user/untrusted docs:**
  - `cit.get('doc_name')`, `cit.get('heading')`, and `cit.get('excerpt')` are interpolated directly into raw HTML `<div class='citation-box'>...</div>` with `unsafe_allow_html=True` and **no `html.escape()`**. A crafted PDF/TXT containing `<img src=x onerror=...>` or HTML tags will render raw HTML in the browser.
- **Authentication & Authorization — NOT IMPLEMENTED:**
  - Single hardcoded `default_student`; zero authentication, zero session isolation, zero access control. Completely unsafe for public/multi-user hosting as-is.
- **File Upload Security (`utils/validators.py` & `document_processing/`):**
  - Extension + size + non-zero checks exist, and `sanitize_filename()` blocks path traversal.
  - **Missing:** Magic-byte/MIME verification, max PDF page count cap, and zip-bomb / decompression size limits for DOCX/PPTX/compressed images.
- **SQLite Security (`database/db.py`):**
  - Parameterized `?` placeholders are used consistently across all queries (safe against SQL injection). However, there is no database encryption or user-scoped authorization checks.
- **Prompt Injection Defense (`utils/validators.py`, `rag/pipeline.py`):**
  - Good baseline defense (`contains_prompt_injection`, `sanitize_untrusted_text`, `<document_evidence>` delimiters), though regex-only filters can be bypassed by paraphrased or non-English (e.g., Hindi/Base64) injection payloads.

### Code Quality & Performance Issues
- **Global Mutable Settings Race Condition (`app.py` lines 185–190):** Mutating the module-level `settings` singleton per script run causes cross-session state bleed if more than one user accesses the Streamlit server concurrently.
- **Full Corpus Re-Embedding on Delete (`rag/vector_store.py` lines 97–104):** `delete_document()` calls `_rebuild_index()`, which re-embeds every remaining chunk via SentenceTransformer instead of removing vectors from FAISS or reconstructing stored embeddings.
- **Non-Atomic Vector Store Writes & No File Locking (`rag/vector_store.py` lines 54–60):** `chunks_meta.json` and `faiss.index` are written directly without temp-file atomic rename (`os.replace`) or mutex locks, risking index/metadata desync under concurrent writes.
- **Unused Dependencies & Dead Config:** `chromadb`, `langchain`, `langchain-community`, `langchain-ollama` in `requirements.txt` and `settings.vector_backend` are unused dead weight.
- **Code Duplication:** Context-building and language-instruction boilerplate are duplicated across `rag/pipeline.py`, `features/summarizer.py`, `features/notes_generator.py`, `features/mcq_generator.py`, and `features/viva_generator.py`.
- **Import Startup Latency:** Importing `torch` + `sentence_transformers` + `faiss` takes ~15s cold start on this Windows host.
- **Config vs Docs Drift:** `.env.example` (`MAX_FILE_SIZE_MB=200`, `OLLAMA_NUM_CTX=2048`) vs `config/settings.py` (`50`, `2048`) vs `README.md`/`PROJECT_REPORT.md` (`num_ctx=4096`).
