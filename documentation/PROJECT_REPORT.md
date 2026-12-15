# 1. Project Report: AI-Powered Document Understanding and Learning Assistant Using RAG and NLP

---

## 2. Abstract

Students frequently study from heterogeneous digital and scanned materials—PDF textbooks, Word lecture notes, PowerPoint slide decks, CSV datasets, plain-text notes, and images. General-purpose Large Language Models (LLMs) often hallucinate unsupported facts, omit exact page references, and depend on paid cloud APIs that raise privacy and cost concerns. This project implements a complete, local, open-source **AI-Powered Document Understanding and Learning Assistant** powered by **Retrieval-Augmented Generation (RAG)** and **Natural Language Processing (NLP)**. Built with **Python, Streamlit, PyMuPDF, `python-docx`, `python-pptx`, `pandas`, Tesseract/RapidOCR, NLTK, spaCy, Sentence-Transformers (`all-MiniLM-L6-v2`), FAISS, LangChain text splitters, BM25 (`rank-bm25`), Ollama (`llmgpu:latest` / Qwen2.5 3.1B Q4_K_M), and SQLite**, the application provides document-grounded conversational Q&A with verifiable page-level citations, bilingual English and Hindi explanations, automated study notes with PDF/DOCX export, difficulty-calibrated MCQ generation, an interactive quiz engine with performance analytics, and viva-voce preparation. On automated testing (`pytest -v`), all **11/11** unit and integration tests passed, and on a live 5-query Ollama benchmark, the system achieved **Recall@3 = 1.00**, **MRR = 1.00**, **Faithfulness = 1.00**, **5.25 s** average latency, and **100%** refusal of out-of-scope queries.

---

## 3. Introduction

Modern academic workflows require students to synthesize concepts rapidly across dense multi-page documents. Traditional keyword search (`Ctrl+F`) fails when students phrase questions conceptually rather than matching exact keywords, while standalone LLMs lack access to course-specific notes and cannot verify claims against page numbers. Retrieval-Augmented Generation bridges this gap by indexing user-provided study materials into a dense semantic vector space and retrieving only the most relevant evidence passages prior to answer synthesis. By combining dense vector similarity with lexical BM25 matching, sentence-boundary NLP chunking, prompt-injection safeguards, and local open-weight LLM inference via Ollama, this assistant runs completely offline on consumer hardware (including 4 GB VRAM GPUs) while transforming static study files into an interactive, verifiable learning workspace.

---

## 4. Problem Statement

1. **Fragmented Study Formats**: Academic materials exist across PDFs, DOCX documents, PPTX slides, CSV tables, TXT files, and scanned images that are cumbersome to query uniformly.
2. **Hallucination & Missing Citations**: Standard LLMs generate plausible-sounding but ungrounded explanations without verifiable document or page citations.
3. **Privacy & API Cost Barriers**: Uploading personal notes or proprietary research papers to external paid APIs introduces cost and confidentiality risks.
4. **Lack of Active Learning Workflows**: Students need more than chat—they need exam-oriented notes, exportable summaries, MCQs, interactive quizzes, viva preparation, and Hindi language accessibility.

---

## 5. Objectives

- Build an end-to-end **local RAG pipeline** prioritizing uploaded study documents and refusing unsupported queries.
- Support multi-format document ingestion (**PDF, DOCX, PPTX, TXT, CSV**) plus **OCR** for scanned PDFs and image files while preserving document names, page numbers, and headings.
- Implement **NLP preprocessing and sentence-preserving semantic chunking** with NLTK, spaCy, and LangChain splitters.
- Index 384-dimensional `all-MiniLM-L6-v2` embeddings in a persistent **FAISS** vector store with **hybrid semantic + BM25 retrieval**, duplicate removal, and metadata filtering.
- Integrate local **Ollama** open-weight models tuned for consumer GPUs (e.g., 4 GB VRAM NVIDIA T600).
- Deliver a responsive **Streamlit** interface featuring Home Dashboard, Document Upload & Processing Status, Intelligent Chat, Notes Generator (PDF/DOCX export), MCQ Generator, Interactive Quiz, Viva Preparation, Document Library, and Settings.
- Enforce **security and reliability** via file validation, size limits, SHA-256 deduplication, untrusted-data prompt-injection defenses, and synchronized deletion across SQLite and FAISS.

---

## 6. Literature Review

1. **Retrieval-Augmented Generation (Lewis et al., 2020)**: Demonstrated that pairing parametric sequence-to-sequence models with a non-parametric dense vector index reduces factual hallucination and enables provenance attribution without retraining the LLM.
2. **Sentence-BERT (Reimers & Gurevych, 2019)**: Introduced bi-encoder Siamese transformer architectures (`all-MiniLM-L6-v2`) capable of encoding passages into fixed 384-dimensional vectors for millisecond-scale cosine similarity search.
3. **FAISS (Johnson et al., 2019)**: Provides high-throughput similarity search (`IndexFlatIP` on L2-normalized vectors) suitable for exact local nearest-neighbor retrieval.
4. **Hybrid Lexical + Dense Retrieval (BM25 + Dense)**: Robertson & Zaragoza's BM25 complements dense embeddings on exact technical acronyms, formulas, and proper nouns, improving recall when combined via weighted score fusion.
5. **Prompt Injection in RAG Systems**: Treating retrieved document passages as untrusted data inside explicit XML-style delimiters (`<document_evidence>`) and filtering instruction-override patterns mitigates indirect prompt-injection attacks.

---

## 7. System Architecture

![System Architecture](system_architecture.png)

```mermaid
flowchart LR
    U[Student Uploads: PDF, DOCX, PPTX, TXT, CSV, Images] --> V[Validators & SHA-256 Dedup]
    V --> E[Extractors: PyMuPDF, python-docx, python-pptx, pandas, Tesseract/RapidOCR]
    E --> N[NLP Cleaning & Sanitization: NLTK Punkt + spaCy Keywords]
    N --> C[Semantic Chunker + Metadata Attachment]
    C --> M[all-MiniLM-L6-v2 384-d L2-Normalized Embeddings]
    M --> F[(FAISS IndexFlatIP + chunks_meta.json)]
    Q[User Query / Learning Task] --> R[Query Rewriter + Hybrid Retriever: FAISS + BM25]
    F --> R
    R --> G{Relevance Gate >= 0.22?}
    G -- No --> REF[Explicit Refusal: Info Not Available]
    G -- Yes --> L[Local Ollama LLM: Qwen2.5 3.1B / llmgpu:latest]
    L --> OUT[Grounded Answer + Verified Citations / Notes / MCQs / Quiz / Viva]
    OUT --> DB[(SQLite: users, documents, chat_history, quiz_results, learning_history)]
```

---

## 8. Technology Stack

| Layer | Technology / Library | Purpose |
| --- | --- | --- |
| Frontend UI | Streamlit (`1.58.0`) | 9-view interactive web dashboard and workflows |
| Visualization | Plotly (`6.8.0`), Matplotlib (`3.10.3`) | Library analytics, quiz trend charts, evaluation plots |
| Document Processing | PyMuPDF (`1.28.2`), `python-docx` (`1.2.0`), `python-pptx` (`1.0.2`), `pandas` (`2.3.3`) | Structured extraction preserving page numbers and headings |
| OCR | `pytesseract` (`0.3.13`), `rapidocr-onnxruntime` (`1.4.4`), Pillow | Scanned PDF and image text extraction |
| NLP | NLTK (`3.10.0`), spaCy (`3.8.18`, `en_core_web_sm`), `rank-bm25` (`0.2.2`) | Sentence splitting, keyword extraction, lexical scoring |
| Embeddings & Vector Store | `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu` (`1.16.0`), `langchain-text-splitters` | 384-d dense vectors and persistent cosine index |
| LLM Runtime | Ollama (`0.6.3`), `llmgpu:latest` (Qwen2.5 3.1B Q4_K_M) | Local open-weight inference (`num_ctx=4096`) |
| Persistence & Export | SQLite (`sqlite3`), ReportLab (`4.5.1`) | Metadata, history, quiz storage, and PDF/DOCX export |
| Testing | `pytest` (`9.0.3`) | Automated unit, integration, and benchmark testing |

---

## 9. Methodology

The project followed an 11-phase iterative engineering methodology:
1. **Environment & Structure Setup**: Configured modular packages (`config`, `document_processing`, `rag`, `features`, `database`, `utils`, `tests`) and `.env`-backed settings.
2. **Document Extraction & OCR**: Built format-specific readers in `document_processing/` with page/slide/section metadata preservation and automatic OCR triggering (`< 40` extracted characters per PDF page).
3. **NLP Preprocessing & Chunking**: Implemented NFKC normalization, de-hyphenation, NLTK Punkt sentence segmentation, spaCy keyword extraction, and sentence-preserving overlapping chunks (`chunk_size=700`, `chunk_overlap=120`).
4. **Vector Indexing & Hybrid Retrieval**: Implemented L2-normalized embeddings (`all-MiniLM-L6-v2`), persistent FAISS `IndexFlatIP`, BM25 fusion (`0.72 * semantic + 0.28 * lexical`), Jaccard deduplication (`0.85`), and relevance gating (`0.22`).
5. **Local LLM Integration & Grounding**: Connected Ollama with `num_ctx=4096` and `repeat_penalty=1.15` for 4 GB VRAM stability, enforcing strict `<document_evidence>` grounding and refusal rules.
6. **Student Features & Multilingual UI**: Built Chat, Summarizer, 6-style Notes Generator (PDF/DOCX export), MCQ Generator, Interactive Quiz Engine, Viva Generator, Document Library, and Settings in `app.py`.
7. **Verification & Documentation**: Tested every module via `pytest -v`, verified Streamlit HTTP 200 startup, and benchmarked live Ollama responses.

---

## 10. RAG Implementation

- **Chunking (`rag/chunking.py`)**: Sentences from `split_sentences()` are grouped into blocks up to 700 characters with ~120-character word-aligned overlap and fallback to `RecursiveCharacterTextSplitter`. Each `DocumentChunk` stores `chunk_id`, `doc_id`, `doc_name`, `file_type`, `page_number`, `heading`, `chunk_index`, `ocr_used`, and `keywords`.
- **Embeddings (`rag/embeddings.py`)**: `EmbeddingModel` loads `sentence-transformers/all-MiniLM-L6-v2` with `local_files_only=True` first (enabling fast offline startup from local cache) and outputs float32 L2-normalized 384-d vectors.
- **Vector Store (`rag/vector_store.py`)**: `FaissVectorStore` persists `faiss.index` (`IndexFlatIP`) and `chunks_meta.json`. Deleting a document via `delete_document(doc_id)` filters out its chunks and rebuilds the exact FAISS index.
- **Hybrid Retrieval & Quality Controls (`rag/retriever.py`)**: `HybridRetriever` optionally rewrites short follow-up queries using recent user messages, combines FAISS semantic similarity with `BM25Okapi` lexical scores, removes near-duplicate chunks (`Jaccard >= 0.85`), and flags low-scoring results (`is_relevant = False`) so the pipeline refuses out-of-scope questions.

---

## 11. NLP Implementation

1. **Unicode & Structural Cleaning (`document_processing/text_cleaner.py`)**: `clean_extracted_text()` applies NFKC normalization, strips control characters, repairs hyphenated line breaks (`infor-\nmation` → `information`), and normalizes line spacing.
2. **Sentence Tokenization**: `split_sentences()` uses NLTK's `punkt` / `punkt_tab` tokenizer with spaCy sentencizer and regex fallback (supporting English and Hindi danda `।` punctuation).
3. **Keyword Extraction**: `extract_keywords()` uses spaCy `en_core_web_sm` POS tagging (`NOUN`, `PROPN`, `ADJ`) and lemmatization with NLTK English stopword removal.
4. **Prompt-Injection Sanitization (`utils/validators.py`)**: `contains_prompt_injection()` and `sanitize_untrusted_text()` neutralize override phrases (e.g., `"ignore previous instructions"`, `"reveal system prompt"`) and triple-backtick delimiters before chunks enter the LLM context.
5. **Multilingual Detection (`utils/helpers.py`)**: `detect_hindi_request()` detects Hindi UI selection, Devanagari Unicode range (`\u0900-\u097F`), and natural-language Hindi triggers (`"in hindi"`, `"hindi me"`).

---

## 12. Database Design

`database/db.py` manages a local SQLite database (`data/study_assistant.db`) with five normalized tables without storing raw sensitive document bodies:

- **`users`**: `user_id` (PK), `display_name`, `preferred_language`, `created_at`
- **`documents`**: `doc_id` (PK), `user_id`, `file_name`, `file_type`, `file_size`, `file_hash`, `num_pages`, `chunk_count`, `extraction_status`, `processing_status`, `ocr_used`, `error_message`, `created_at`
- **`chat_history`**: `id` (PK), `user_id`, `session_id`, `role`, `message`, `citations_json`, `language`, `doc_filter`, `created_at`
- **`quiz_results`**: `id` (PK), `user_id`, `topic`, `difficulty`, `total_questions`, `correct_answers`, `score_percent`, `details_json`, `created_at`
- **`learning_history`**: `id` (PK), `user_id`, `activity_type`, `title`, `metadata_json`, `created_at`

---

## 13. Results

![Evaluation Metrics](evaluation_metrics.png)

Live end-to-end evaluation (`tests/evaluate_live_rag.py`) executed on **NVIDIA T600 (4 GB VRAM)** with **Ollama `llmgpu:latest` (Qwen2.5 3.1B Q4_K_M, `num_ctx=4096`)**:

| Query | Top Retrieved Document | Hybrid Score | Grounded | Latency (ms) |
| --- | --- | --- | --- | --- |
| Q1: How does RAG reduce LLM hallucinations? | `rag_architecture.txt` | `0.336` | Yes | `6406.9` |
| Q2: What embedding model and dimension are used in the RAG pipeline? | `rag_architecture.txt` | `0.319` | Yes | `5054.1` |
| Q3: What metadata is attached to every chunk? | `rag_architecture.txt` | `0.304` | Yes | `4416.1` |
| Q4: Which NLP libraries are used for tokenization? | `nlp_foundations.txt` | `0.430` | Yes | `4468.2` |
| Q5: What does cosine similarity measure? | `nlp_foundations.txt` | `0.594` | Yes | `5910.9` |

- **Recall@3**: `1.00` (5/5 queries retrieved the exact source document in top 3)
- **Mean Reciprocal Rank (MRR)**: `1.00` (5/5 queries ranked the exact source document #1)
- **Faithfulness Rate**: `1.00` (5/5 answers contained verified source concepts without hallucination)
- **Average End-to-End Latency**: `5251.2 ms` (~5.25 seconds per query)
- **Out-of-Scope Refusal**: Passed (`"What is the boiling point of liquid nitrogen on Mars?"` properly rejected with `is_grounded=False`)
- **Multilingual Hindi Check**: `hindi_grounded=True`, `hindi_has_devanagari=True`
- **Notes & Export Verification**: Generated `2548` characters of Exam-Oriented Notes; exported valid DOCX (`38,088` bytes) and PDF (`4,860` bytes)
- **MCQ, Quiz & Viva Verification**: Generated MCQs, scored interactive quiz (`100.0%`), and generated mixed-tier Viva questions.

---

## 14. Testing

All automated tests in `tests/` were executed via `pytest -v`:

- **`tests/test_document_processing.py` (6/6 PASSED)**:
  - `test_pdf_extraction`: Verified 2-page PDF extraction, page numbers, and headings.
  - `test_docx_extraction`: Verified DOCX headings, paragraphs, and table pipe-formatting.
  - `test_pptx_extraction`: Verified PPTX slide title, body text, and speaker notes extraction.
  - `test_txt_and_csv_extraction`: Verified TXT decoding and pandas CSV row-sectioning.
  - `test_ocr_image_and_scanned_pdf`: Verified OCR on standalone PNG images and image-only scanned PDFs (`rapidocr`).
  - `test_nlp_cleaning_and_security`: Verified de-hyphenation, NLTK sentence splitting, spaCy keyword extraction, extension validation, and prompt-injection filtering.
- **`tests/test_retrieval.py` (3/3 PASSED)**:
  - `test_chunking_and_embeddings`: Verified metadata attachment and 384-d embeddings.
  - `test_faiss_retrieval_metadata_filtering_and_deletion`: Verified cosine search, `doc_ids_filter`, irrelevant query gating, and document deletion.
  - `test_retrieval_benchmark_dataset`: Verified Recall@3 and MRR >= 0.8 on a 5-query verified corpus.
- **`tests/test_chat.py` (2/2 PASSED)**:
  - `test_chat_citations_and_irrelevant_handling`: Verified grounded citations, irrelevant refusal, Hindi routing, SQLite persistence, and document deletion.
  - `test_notes_mcq_quiz_and_viva`: Verified Notes + PDF/DOCX export, 4-option MCQ generation, Quiz scoring persistence, and Viva generation.
- **UI Startup Check**: `streamlit run app.py --server.headless true --server.port 8599` verified returning `HTTP_STATUS=200`.

---

## 15. Limitations

1. **Hardware Constraints**: On 4 GB VRAM GPUs (e.g., NVIDIA T600), running Ollama with its default 32K context window causes memory pressure and timeouts; capping `num_ctx=4096` resolves this cleanly.
2. **Compact Model Multilingual Fluency**: Quantized 3B models (`llmgpu:latest`) answer accurately in English, whereas complex Hindi Devanagari explanations can exhibit minor phrasing artifacts compared to 7B+ parameter models (e.g., `qwen2.5:7b` on >= 8 GB VRAM).
3. **Hindi PDF Font Rendering**: ReportLab's default Type1 Helvetica font supports Latin text cleanly; exporting pure Devanagari Hindi notes to DOCX preserves full Unicode Devanagari, while PDF export works best for English/ASCII text unless a Unicode Devanagari TTF font is registered.
4. **OCR Dependency**: Complex handwritten notes or heavily skewed scans may yield lower OCR accuracy than clean printed scans.

---

## 16. Future Scope

- Add optional **cross-encoder reranking** (e.g., `ms-marco-MiniLM-L-6-v2`) for large multi-hundred-page textbook collections.
- Register a Devanagari TrueType font (e.g., Noto Sans Devanagari) in ReportLab for native Hindi PDF note exports.
- Implement multi-user login authentication and per-course workspaces.
- Add spaced-repetition flashcards (SM-2 scheduling) derived from missed quiz questions.
- Add speech-to-text and text-to-speech (`pyttsx3`) for interactive voice viva practice.

---

## 17. Conclusion

This project delivers a complete, tested, privacy-preserving **AI-Powered Document Understanding and Learning Assistant** built entirely with open-source RAG, NLP, and local LLM technologies. Through multi-format ingestion with OCR fallback, sentence-aware chunking, hybrid FAISS + BM25 retrieval, strict prompt-injection safeguards, verified source citations, bilingual English/Hindi support, and integrated study workflows (Notes, MCQs, Quizzes, Viva), the system empowers students to study directly from their own materials without hallucinations or paid cloud dependencies.

---

## 18. References

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
2. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019.
3. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-scale similarity search with GPUs (FAISS)*. IEEE Transactions on Big Data.
4. Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
5. PyMuPDF Documentation — https://pymupdf.readthedocs.io/
6. Sentence-Transformers (`all-MiniLM-L6-v2`) — https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
7. Ollama Local LLM Runtime — https://ollama.com/
8. Streamlit Documentation — https://docs.streamlit.io/
