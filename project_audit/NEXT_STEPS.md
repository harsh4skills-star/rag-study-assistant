# Recommended Development Roadmap (`NEXT_STEPS.md`)

This roadmap prioritizes stabilizing what you have built, fixing security/architecture blockers, and then adding the missing **EDUJARVIS** features in a realistic order.

---

## Phase 1: Immediate Stabilization & Hygiene (1–2 Days)

1. **Recreate Python Environment & Cache Models Locally:**
   - Replace the broken `.venv` (which references `C:\Users\eastd\...`) with a fresh virtual environment on your machine.
   - Pre-download required offline assets:
     - `python -m spacy download en_core_web_sm`
     - `python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"`
     - Cache `sentence-transformers/all-MiniLM-L6-v2` so all **14/14** pytest tests pass offline.
   - Create `.env` from `.env.example` and set `OLLAMA_MODEL` to an actually installed model (e.g., `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M` or pull `qwen2.5:3b` for faster responses on smaller GPUs).
2. **Fix Quick Code Bugs:**
   - Escape HTML (`html.escape()`) on all citation fields rendered via `unsafe_allow_html=True` in `app.py`.
   - Wire `DocumentSummarizer` (`features/summarizer.py`) into a UI section/tab or button so it isn't dead code.
   - Add `is_relevant` checking in `NotesGenerator`, `MCQGenerator`, and `VivaGenerator`.
   - Scope `Quiz Interface` radio keys by a quiz session UUID (`key=f"quiz_{quiz_id}_ans_{idx}"`).
   - Clean up unused packages from `requirements.txt` (`chromadb`, `langchain`, `langchain-community`, `langchain-ollama`) unless you plan to use them.
   - Clean up orphaned `IF.pdf` `Processing`/`Failed` DB rows and stale files in `data/uploads/`.

---

## Phase 2: Architecture & Performance Fixes (3–5 Days)

1. **Eliminate Global `settings` Mutation:**
   - Pass per-session retrieval/LLM parameters (`chunk_size`, `similarity_threshold`, `num_ctx`, `max_context_chars`, `use_hybrid_search`) explicitly as method arguments rather than mutating the global `settings` object in `app.py`.
2. **Optimize FAISS Deletion & Persistence:**
   - Replace full-corpus re-embedding in `FaissVectorStore.delete_document()` with `faiss.IndexIDMap2` (`remove_ids`) or vector reconstruction (`index.reconstruct_n`), and write `chunks_meta.json` + `faiss.index` atomically via temp files + file locks.
3. **Fix Hybrid Retrieval Cutoff:**
   - Increase dense candidate fetch in `HybridRetriever.retrieve()` (or compute dense + BM25 over aligned candidate sets) so lexically strong chunks outside top-12 dense rank still receive their true semantic score.
4. **Upgrade Multilingual Retrieval (Hindi + English):**
   - Replace `all-MiniLM-L6-v2` with a compact multilingual embedding model (e.g., `intfloat/multilingual-e5-small` or `BAAI/bge-m3` if RAM permits) so Hindi queries accurately retrieve English study notes.
   - Install Tesseract Hindi language pack (`hin`) if scanned Hindi textbooks are a target use case, and consider WeasyPrint / HTML-to-PDF or `fpdf2` (with HarfBuzz/raqm) for proper Devanagari PDF shaping.

---

## Phase 3: Core EDUJARVIS Missing Features (1–3 Weeks)

1. **Multi-User Accounts & Backend API Separation (Required Before Any Public Launch):**
   - Separate the backend into **FastAPI** (REST + SSE streaming) and keep Streamlit/React/Next.js purely as a client.
   - Implement real authentication (email/password with Argon2/bcrypt or OAuth, JWT/session cookies), enforce `user_id` isolation across SQLite/Postgres and per-user vector namespaces (e.g., Qdrant/Chroma/pgvector with `user_id` metadata filters).
   - Propagate `user_id` into `NotesGenerator`, `MCQGenerator`, `VivaGenerator`, and `DatabaseManager`.
2. **Study Planner:**
   - Add SQLite tables (`study_plans`, `study_tasks`, `flashcards`) and implement an AI-assisted schedule builder (exam date + syllabus docs -> daily topic plan) plus SM-2 spaced repetition tied to missed quiz questions.
3. **Dedicated Doubt Solver Mode:**
   - Add a mode toggle between **Strict Document RAG** (refuses outside info) and **Guided Concept Tutor / Doubt Solver** (allows general pedagogical explanations while clearly labeling what comes from uploaded notes vs general knowledge), plus optional image/screenshot math/diagram OCR input.
4. **Voice Assistant (Viva & Hands-Free Q&A):**
   - Integrate browser-side Web Speech API or `streamlit_mic_recorder` + local `faster-whisper` (`base`/`small`) for STT, and `piper-tts` (offline) or browser `speechSynthesis` for TTS—especially valuable inside `Viva Preparation` for simulated oral interviews.

---

## Phase 4: Production Readiness & Zero-Cost Hosting Strategy

- **If targeting 100% free student use offline:** Package the app as a one-click local installer (bundled Python + pre-cached embedding model + Ollama model pull script).
- **If targeting a public web URL:**
  - Migrate SQLite -> managed Postgres (e.g., Supabase/Neon free tier) + pgvector/Qdrant Cloud free tier.
  - Abstract `LLMClient` behind a provider interface supporting **both** local Ollama and free-tier/low-cost cloud inference (Groq / Gemini / OpenRouter) with per-user rate limiting, token quotas, and upload size/page caps.
  - Add file magic-byte validation, zip-bomb protection, automated CI tests (mocking embeddings for fast offline CI), and structured logging.
