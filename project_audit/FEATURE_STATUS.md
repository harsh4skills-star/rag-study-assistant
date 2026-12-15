# Feature-by-Feature Implementation Status (`FEATURE_STATUS.md`)

This classification reflects the **actual code and runtime behavior** inspected in `app.py`, `features/`, `rag/`, `document_processing/`, `database/`, and `tests/`.

## Summary Classification Matrix

| Requested Feature | Status Classification | Evidence & Details |
| --- | --- | --- |
| **AI study tutor** (`Intelligent Chat`) | **2. Implemented but not tested (live)** *(Offline fallback & tests exist; live Ollama path not executed in pytest)* | `features/chat.py` + `rag/pipeline.py` + `app.py` implement streaming RAG Q&A with history, quick prompts, and citations. Tested in `test_chat.py` with `use_llm=False` and mocked error, but `test_chat.py` fails on this machine without `all-MiniLM-L6-v2` cached. |
| **PDF upload and question answering** | **3. Partially implemented / Environment-blocked** | Extraction + OCR (`pdf_reader.py`, `ocr_processor.py`) are **fully implemented and tested (7/7 passed)**, and Q&A pipeline is implemented. However, live embedding/indexing tests failed here due to missing local HuggingFace model cache (`all-MiniLM-L6-v2`), and `IF.pdf` has 2 failed/stuck rows in DB alongside 1 indexed row. |
| **Smart notes generation** | **2. Implemented but not tested (live)** *(with gap)* | `features/notes_generator.py` implements 6 note styles, streaming, and DOCX/PDF export (`python-docx` + ReportLab). Tested with `use_llm=False` (both in `test_chat.py` and directly against the 729-chunk index). **Gap:** does not enforce `is_relevant` gating when a topic is absent from docs. |
| **Quiz generation** (`MCQ Generator` + `Quiz Interface`) | **2. Implemented but not tested (live)** *(with fallback limitations)* | `features/mcq_generator.py` + `features/quiz.py` + `app.py` generate Easy/Medium/Hard 4-option MCQs, grade interactive forms, render Matplotlib charts, and persist results to SQLite. **Gap:** offline `_fallback_mcqs` produces trivially guessable dummy distractors; no `is_relevant` gating on topic queries. |
| **Viva preparation** *(Bonus implemented feature)* | **2. Implemented but not tested (live)** | `features/viva_generator.py` generates Basic/Intermediate/Advanced/Technical/Mixed oral Q&A with model answers and explanations. |
| **Document summarization** (`DocumentSummarizer`) | **3. Partially implemented (Orphaned Backend)** | `features/summarizer.py` implements `DocumentSummarizer.summarize()` and `app.py` initializes it in `services["summarizer"]`, **but `app.py` never calls it anywhere**. Only a generic chat quick-prompt exists. |
| **Study planner** | **5. Not implemented** | Zero code, zero UI, zero database tables for schedules, calendars, study goals, or spaced repetition (`PROJECT_REPORT.md` lists SM-2 flashcards under "Future Scope"). |
| **Doubt solver** | **3. Partially implemented** *(Subsumed by Chat)* | There is no dedicated Doubt Solver module (e.g., step-by-step math/code/image doubt solver or non-document general tutor). Only document-restricted `Intelligent Chat` exists, which refuses questions not found in uploaded files. |
| **Voice assistant** | **5. Not implemented** | Zero STT/TTS code anywhere in the project. `SpeechRecognition` and `streamlit_mic_recorder` are installed globally on the host Python, not in `requirements.txt` and not imported anywhere. Listed under "Future Scope" in `PROJECT_REPORT.md`. |
| **Hindi and English support** | **3. Partially implemented** | UI selector (`English`/`Hindi`), Devanagari/phrase detection (`detect_hindi_request`), prompt instructions for Hindi Devanagari output, and Windows `Nirmala.ttc`/`ARIALUNI.TTF` PDF font registration exist. **Gaps:** UI labels themselves are English-only; OCR is hardcoded to `lang="eng"` in `ocr_processor.py` line 51; small 3B local models struggle with fluent Hindi; ReportLab lacks Indic complex-script shaping for PDF exports. |
| **Student dashboard** | **1. Fully implemented and tested (UI/DB)** | `Home Dashboard` in `app.py` renders 4 KPI metrics, Plotly document chunk bar chart, quiz score trend line chart, and recent learning activity table from SQLite. |
| **Progress tracking** | **3. Partially implemented** | Quiz scores (`quiz_results`) and activity logs (`learning_history`) are persisted in SQLite and charted on `Home Dashboard`. **Gaps:** No topic mastery breakdown, weak-area detection, study streak/time tracking, or goal completion metrics; `quiz_results` currently has 0 rows in `data/study_assistant.db`. |
| **User accounts** | **5. Not implemented** *(Single-profile stub only)* | SQLite `users` table has one hardcoded row (`user_id="default_student"`). `Settings` only edits `display_name` and `preferred_language`. There is no signup, login, password hashing, session auth, or multi-user data isolation. |

---

## Detailed Notes on Broken / Incomplete Workflows

1. **Orphaned `DocumentSummarizer`:** Instantiated in `app.py` line 65 (`summarizer = services["summarizer"]`) but never referenced on any page.
2. **Offline / JSON-Failure Fallback Quality:** When Ollama is offline or a small model outputs malformed JSON, `MCQGenerator._fallback_mcqs` fills 3 of 4 options with obvious placeholder strings (`"It ignores all source metadata and relies exclusively on random guessing."`).
3. **Missing Topic Relevance Refusal in Generators:** `NotesGenerator`, `MCQGenerator`, and `VivaGenerator` retrieve chunks for a topic without checking `retrieval["is_relevant"]`, causing generation from unrelated chunks if the topic is missing from uploaded notes.
4. **OCR Hindi Limitation:** `pytesseract.image_to_string(image, lang="eng")` only requests English OCR; RapidOCR's default ONNX models are also primarily Chinese/English, meaning scanned Hindi PDFs are poorly supported.
5. **Quiz Form State Reset Edge Case:** `Quiz Interface` uses `key=f"quiz_ans_{idx}"` in `st.radio`, which can retain stale selections across consecutive quizzes of matching lengths if keys aren't cleared or scoped by quiz ID.
