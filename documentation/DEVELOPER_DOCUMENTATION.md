# Developer Documentation

## 1. Module Architecture

| Package | File | Responsibility |
| --- | --- | --- |
| `config` | `settings.py` | Centralized `Settings` dataclass, `.env` loading, directory initialization, Tesseract auto-detection |
| `document_processing` | `pdf_reader.py` | PyMuPDF (`pymupdf`) page extraction, heading inference via font size, automatic OCR fallback for scanned pages |
| `document_processing` | `docx_reader.py` | `python-docx` paragraph, heading-style, table, and page-break extraction |
| `document_processing` | `pptx_reader.py` | `python-pptx` slide title, text, table, and speaker-notes extraction |
| `document_processing` | `ocr_processor.py` | Tesseract OCR with automatic `rapidocr-onnxruntime` fallback for images & scanned PDFs |
| `document_processing` | `text_cleaner.py` | Unicode normalization, de-hyphenation, NLTK Punkt sentence splitting, spaCy keyword extraction |
| `document_processing` | `loader.py` | Unified dispatcher for PDF, DOCX, PPTX, TXT, CSV (`pandas`), and images |
| `rag` | `chunking.py` | Sentence-aware overlapping chunker using `RecursiveCharacterTextSplitter` + rich metadata |
| `rag` | `embeddings.py` | Offline-first `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) wrapper with caching |
| `rag` | `vector_store.py` | Persistent FAISS `IndexFlatIP` + `chunks_meta.json`, supporting metadata filtering and document deletion |
| `rag` | `retriever.py` | Hybrid retrieval (FAISS cosine + `rank_bm25`), Jaccard deduplication, follow-up query rewriting, threshold gating |
| `rag` | `llm.py` | Local Ollama client (`num_ctx=4096`, `repeat_penalty=1.15`) with installed model resolution |
| `rag` | `pipeline.py` | End-to-end ingestion and grounded QA orchestration with prompt-injection defense |
| `features` | `chat.py`, `summarizer.py`, `notes_generator.py`, `mcq_generator.py`, `quiz.py`, `viva_generator.py` | Student-facing workflows + ReportLab PDF / `python-docx` export |
| `database` | `models.py`, `db.py` | SQLite schema (`users`, `documents`, `chat_history`, `quiz_results`, `learning_history`) |
| `utils` | `validators.py`, `citations.py`, `helpers.py` | File validation, prompt-injection sanitization, citation builder, JSON extractor, SHA-256 hashing |

## 2. Extending the System

- **Adding a New File Format**: Add a reader returning `{"file_name", "file_type", "num_pages", "ocr_used", "ocr_engine", "extraction_status", "pages": [...]}` and register its extension in `config/settings.py` (`allowed_extensions`) and `document_processing/loader.py`.
- **Swapping Vector Store**: `FaissVectorStore` exposes `add_chunks`, `delete_document`, `get_chunks`, and `search`. Any ChromaDB or Qdrant adapter implementing those 4 methods plugs directly into `HybridRetriever` and `RAGPipeline`.
- **Hardware Tuning for Local LLMs**: Adjust `OLLAMA_MODEL` and `OLLAMA_NUM_CTX` in `.env` depending on GPU VRAM. On 4 GB GPUs, `num_ctx=4096` with Q4_K_M 1.5B–3B models keeps KV-cache resident in VRAM.

## 3. Running Tests & Benchmarks

```powershell
# Unit & integration tests (offline-safe)
pytest -v

# Live Ollama end-to-end benchmark (requires local Ollama daemon)
python tests/evaluate_live_rag.py
```
