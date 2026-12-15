# AI, LLM, NLP, and RAG Architecture Analysis (`AI_RAG_ANALYSIS.md`)

## 1. Component-by-Component Verification

| Component | Actually Implemented? | Library / Model Used | Implementation Location | Notes / Caveats |
| --- | --- | --- | --- | --- |
| **Large Language Models (LLMs)** | **Yes (Local Open-Weight via Ollama)** | `ollama` Python SDK (`0.4+`) targeting local Ollama server (`http://localhost:11434`). Default config: `llmgpu:latest`; host has `phi4:14b`, `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M`, `qwen3-embedding:4b`. | `rag/llm.py` (`OllamaLLMClient`), `config/settings.py` | Zero paid cloud APIs used. Includes streaming, `keep_alive=15m`, `repeat_penalty=1.15`, `top_p=0.9`, `temperature=0.2`, `num_ctx=2048`. Auto-falls back to extractive snippets if Ollama is offline. |
| **Retrieval-Augmented Generation (RAG)** | **Yes (Genuine Hybrid RAG)** | Custom pipeline combining FAISS dense retrieval + BM25 lexical scoring + prompt grounding + relevance gating. | `rag/pipeline.py` (`RAGPipeline`), `rag/retriever.py` (`HybridRetriever`) | **Genuinely implemented**, not mocked. Enforces `<document_evidence>` XML boundaries, inline `[Document Name, Page X]` citations, and relevance-threshold refusal (`is_relevant`). |
| **Embeddings** | **Yes** | `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, float32, L2-normalized, CUDA if available else CPU). | `rag/embeddings.py` (`EmbeddingModel`) | Tries `local_files_only=True` first, then HuggingFace Hub download. **Caveat:** Not currently cached on this host user profile (`HF cache exists: False`), causing offline embedding tests to fail. |
| **Vector Database** | **Yes (FAISS)** | `faiss-cpu` (`faiss.IndexFlatIP` exact inner-product search on L2-normalized vectors = cosine similarity) + `chunks_meta.json`. | `rag/vector_store.py` (`FaissVectorStore`) | Persistent on disk (`data/vector_store/`). Currently holds **729 chunks** (`IF.pdf`: 722, `MCS-201.pdf`: 7). `chromadb` is in `requirements.txt` but **not implemented**. |
| **NLP** | **Yes (Mostly Rule/NLTK + Unused spaCy POS)** | `nltk` (`punkt`, `punkt_tab`, `stopwords`), `spacy` (`en_core_web_sm` optional), `rank-bm25` (`BM25Okapi`), `unicodedata`, regex. | `document_processing/text_cleaner.py`, `rag/retriever.py`, `utils/helpers.py`, `utils/validators.py` | Sentence splitting uses NLTK Punkt with spaCy/regex fallback. **Caveat:** `rag/chunking.py` calls `extract_keywords(..., use_spacy=False)`, so spaCy POS/lemmatization is bypassed during ingestion; `en_core_web_sm` and NLTK corpora are not installed on this host. |
| **Document Processing & PDF Extraction** | **Yes (Strong)** | `pymupdf` (`fitz`) for PDF, `python-docx` for DOCX, `python-pptx` for PPTX, `pandas` for CSV, `pytesseract` + `rapidocr-onnxruntime` + `Pillow` for OCR/images. | `document_processing/loader.py`, `pdf_reader.py`, `docx_reader.py`, `pptx_reader.py`, `ocr_processor.py` | Preserves page/slide numbers and inferred headings. Triggers OCR automatically when a PDF page yields `< 40` characters. Tested and **7/7 tests passed**. |
| **AI Agents or Orchestration** | **No (Direct Procedural Pipeline)** | Custom Python classes (`RAGPipeline`, `StudyChatService`, `NotesGenerator`, `MCQGenerator`, `VivaGenerator`, `DocumentSummarizer`). | `rag/pipeline.py`, `features/*.py` | Despite `langchain`, `langchain-community`, and `langchain-ollama` in `requirements.txt`, **no LangChain agents, chains, tools, or multi-agent orchestration exist**. Only `RecursiveCharacterTextSplitter` from `langchain_text_splitters` is used. |
| **Conversation Memory** | **Yes (Short Sliding Window + SQLite)** | SQLite `chat_history` table + sliding window slicing (`MAX_HISTORY_TURNS=6`, `limit=8` or `12` from DB). | `features/chat.py`, `database/db.py`, `rag/llm.py` (`_build_messages`) | Persists turns per `(user_id, session_id)`. Also includes heuristic follow-up query rewriting in `HybridRetriever.rewrite_query()` when queries have `<= 6` words or markers like `"this"`, `"in hindi"`, `"iske"`. No summary/vector memory. |
| **Hindi and English Support** | **Partial (Prompt-Level + UI Toggle)** | `detect_hindi_request()` (Devanagari `\u0900-\u097F` + trigger phrases) + LLM system/user prompt instructions + ReportLab Unicode TTF font check. | `utils/helpers.py`, `rag/pipeline.py`, `features/*.py`, `app.py` | Answers in Hindi depend entirely on the chosen Ollama model's multilingual capability. UI controls, OCR (`lang="eng"`), and keyword stopwords remain English-centric. |
| **Voice Input and Output** | **No (Not Implemented)** | None | N/A | Zero STT (Whisper/SpeechRecognition) or TTS (`pyttsx3`/Piper/Coqui) code exists anywhere in the project. |

---

## 2. Deep-Dive: How the RAG Pipeline Works

### Ingestion & Chunking (`rag/pipeline.py` & `rag/chunking.py`)
1. File bytes are validated (`validate_uploaded_file`), filename sanitized (`sanitize_filename`), and hashed via SHA-256 (`compute_sha256`) to skip already-indexed duplicates.
2. `load_document()` extracts page/slide/section dicts with `page_number`, `heading`, `text`, and `ocr_used`.
3. `chunk_extracted_document()` runs `sanitize_untrusted_text()`, splits into sentences via `split_sentences()`, groups sentences up to `chunk_size` (`700` chars default), prepends word-aligned overlap (`120` chars default), and falls back to `RecursiveCharacterTextSplitter` for oversized blocks.
4. `EmbeddingModel.embed_documents()` encodes chunks into L2-normalized 384-d vectors (`all-MiniLM-L6-v2`) and appends them to `FaissVectorStore` (`IndexFlatIP` + `chunks_meta.json`).

### Retrieval & Hybrid Scoring (`rag/retriever.py`)
1. **Query Rewriting:** `rewrite_query()` prepends the last user message (`"{last_user} | Follow-up: {query}"`) if the query is short or contains anaphoric markers (`"this"`, `"that"`, `"in hindi"`, `"iske"`, etc.).
2. **Dense Search:** `FaissVectorStore.search()` fetches `max(top_k * 3, 12)` hits (or scans `len(chunks)` when metadata filtering is active).
3. **Lexical Search:** `BM25Okapi` scores tokenized chunks (`[a-zA-Z0-9\u0900-\u097F]+`) over `text + heading`, normalized by max BM25 score in the candidate pool, and cached per candidate pool key.
4. **Score Fusion:** `final_score = 0.72 * semantic_score + 0.28 * lexical_score` (configurable via `HYBRID_SEMANTIC_WEIGHT`).
5. **Deduplication & Gating:** Near-duplicate chunks (`Jaccard >= 0.85`) are dropped. In `RAGPipeline._prepare_qa()`, if `max_semantic < threshold (0.22)` AND `max_combined < threshold + 0.08 (0.30)`, the query is flagged `is_relevant = False` and refused without calling the LLM.

### Grounding & Prompt-Injection Defense (`rag/pipeline.py` & `utils/validators.py`)
- Incoming user queries are checked with `contains_prompt_injection()` (9 regex patterns for `"ignore previous instructions"`, `"reveal system prompt"`, `"you are now DAN"`, etc.).
- Extracted document chunks pass through `sanitize_untrusted_text()`, replacing matching injection sentences with `[FILTERED_INSTRUCTION_LIKE_TEXT]` and escaping triple backticks (`'''`).
- Document context is wrapped in `<document_evidence>...</document_evidence>` with explicit system instructions treating it as untrusted data.

---

## 3. Notable AI/RAG Weaknesses Observed in Code
1. **No Cross-Encoder Reranking:** Retrieval stops at linear `0.72 * FAISS + 0.28 * BM25` fusion.
2. **BM25 vs Semantic Fusion Cutoff:** `FaissVectorStore.search()` caps returned semantic hits at `max(k*3, 12)` (`12` by default), so chunks outside the top 12 dense hits receive `semantic_score = 0.0` during fusion even if they ranked 13th semantically and 1st lexically.
3. **English-Only Embedding Model for Cross-Lingual Hindi Queries:** `all-MiniLM-L6-v2` is trained primarily on English. If a student asks a question **in Devanagari Hindi** against English PDFs (or vice versa), dense cosine similarity will drop sharply and risk triggering false refusals (`is_relevant = False`), even though the UI encourages Hindi!
4. **Generators Skip Relevance Gate:** `NotesGenerator`, `MCQGenerator`, and `VivaGenerator` ignore `is_relevant` from `HybridRetriever.retrieve()`.
5. **Re-Embedding Entire Index on Delete:** `FaissVectorStore.delete_document()` re-encodes every remaining chunk from scratch instead of deleting vector IDs or reconstructing vectors from FAISS.
