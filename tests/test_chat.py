"""Tests for chat QA, citations, Hindi support, notes export, MCQs, quiz scoring, and viva."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.db import DatabaseManager
from features.chat import StudyChatService
from features.mcq_generator import MCQGenerator
from features.notes_generator import NotesGenerator
from features.quiz import QuizEngine
from features.viva_generator import VivaGenerator
from rag.pipeline import RAGPipeline
from rag.vector_store import FaissVectorStore


def _setup_pipeline(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "test_chat.db")
    store = FaissVectorStore(store_dir=tmp_path / "vec_chat")
    pipeline = RAGPipeline(db=db, vector_store=store)
    study_doc = (
        b"Binary Search Trees (BST) store keys in sorted order such that the left subtree contains "
        b"values smaller than the node and the right subtree contains values greater than the node.\n\n"
        b"Average-case search, insertion, and deletion in a balanced BST take O(log n) time, "
        b"whereas worst-case skewed trees degrade to O(n) time."
    )
    rec = pipeline.ingest_document(study_doc, "bst_notes.txt", save_raw_copy=False)
    return db, pipeline, rec


def test_chat_citations_and_irrelevant_handling(tmp_path):
    db, pipeline, rec = _setup_pipeline(tmp_path)
    chat = StudyChatService(pipeline=pipeline, db=db)

    # Test grounded answer (deterministic offline mode works even without live Ollama)
    resp = chat.ask("What is the average time complexity of BST search?", use_llm=False)
    assert resp.is_grounded is True
    assert len(resp.citations) >= 1
    assert resp.citations[0].doc_name == "bst_notes.txt"
    assert resp.citations[0].page_number == 1

    # Irrelevant question refusal
    bad_resp = chat.ask("Who won the 1998 FIFA World Cup?", use_llm=False)
    assert bad_resp.is_grounded is False
    assert "not find" in bad_resp.answer.lower() or "available" in bad_resp.answer.lower()

    # Hindi request detection
    hindi_resp = chat.ask("Explain BST in Hindi", language="Hindi", use_llm=False)
    assert hindi_resp.language == "Hindi"

    # Chat history persisted in SQLite
    history = chat.get_history()
    assert len(history) == 6

    # Document deletion removes DB + vector store entries
    assert pipeline.delete_document(rec.doc_id) is True
    assert pipeline.vector_store.total_chunks == 0


def test_notes_mcq_quiz_and_viva(tmp_path):
    db, pipeline, _ = _setup_pipeline(tmp_path)

    notes_gen = NotesGenerator(pipeline)
    notes_md, citations = notes_gen.generate_notes(
        note_type="Short Notes", topic="Binary Search Trees", use_llm=False
    )
    assert "Binary Search Trees" in notes_md or "bst_notes.txt" in notes_md
    assert len(citations) >= 1

    docx_bytes = notes_gen.export_docx_bytes("BST Notes", notes_md, citations)
    pdf_bytes = notes_gen.export_pdf_bytes("BST Notes", notes_md, citations)
    assert len(docx_bytes) > 500
    assert pdf_bytes.startswith(b"%PDF")

    mcq_gen = MCQGenerator(pipeline)
    mcqs = mcq_gen.generate_mcqs(num_questions=2, difficulty="Medium", use_llm=False)
    assert len(mcqs) >= 1
    assert len(mcqs[0].options) == 4
    assert mcqs[0].correct_answer in mcqs[0].options
    assert "bst_notes.txt" in mcqs[0].source_reference

    quiz_engine = QuizEngine(db)
    user_answers = {0: mcqs[0].correct_answer}
    report = quiz_engine.evaluate_quiz(mcqs, user_answers, topic="BST", difficulty="Medium")
    assert report["correct_answers"] == 1
    assert report["score_percent"] > 0
    assert len(db.list_quiz_results()) == 1

    viva_gen = VivaGenerator(pipeline)
    viva = viva_gen.generate_viva(level="Basic", num_questions=2, use_llm=False)
    assert len(viva) >= 1
    assert "bst_notes.txt" in viva[0].source_reference

    # Verify streaming methods work cleanly in offline mode as well
    chat = StudyChatService(pipeline=pipeline, db=db)
    meta, token_iter = chat.prepare_stream_ask("Explain BST time complexity", use_llm=False)
    streamed_text = "".join(token_iter)
    assert meta["is_grounded"] is True
    assert len(streamed_text) > 10

    note_cits, note_stream = notes_gen.prepare_notes_stream("Short Notes", "BST", use_llm=False)
    streamed_notes = "".join(note_stream)
    assert len(note_cits) >= 1
    assert len(streamed_notes) > 10

    # Verify Hindi Devanagari PDF export succeeds cleanly
    hindi_pdf = notes_gen.export_pdf_bytes("Hindi Study Notes", "## मुख्य बिंदु\n- बाइनरी सर्च ट्री (BST) O(log n) में खोज करता है।", note_cits)
    assert hindi_pdf.startswith(b"%PDF")

    # Verify dict-style MCQ option normalization
    norm = mcq_gen._normalize_mcqs(
        [
            {
                "question": "What is BST average search time?",
                "options": {"A": "O(log n)", "B": "O(n^2)", "C": "O(2^n)", "D": "O(n!)"},
                "correct_answer": "A",
                "explanation": "Balanced BST halves the search space each step.",
                "source_reference": "bst_notes.txt, Page 1",
            }
        ],
        "Medium",
        [{"metadata": {"doc_name": "bst_notes.txt", "page_number": 1}}],
    )
    assert len(norm) == 1
    assert norm[0].correct_answer == "O(log n)"


def test_missing_ollama_model_graceful_fallback_and_full_delete(tmp_path, monkeypatch):
    """Ensure missing/errored Ollama model never crashes and deletion removes file, vectors, and DB rows."""
    from config.settings import settings
    from rag.llm import LLMClientError

    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    db = DatabaseManager(db_path=tmp_path / "del.db")
    store = FaissVectorStore(store_dir=tmp_path / "del_vec")
    pipeline = RAGPipeline(db=db, vector_store=store)
    rec = pipeline.ingest_document(b"AVL trees maintain balance factor in {-1, 0, 1}.", "avl.txt", save_raw_copy=True)

    # Confirm raw file exists when save_raw_copy=True
    saved_files = list(settings.upload_dir.glob(f"{rec.doc_id}_*"))
    assert len(saved_files) == 1

    # Simulate Ollama available but model missing (404)
    monkeypatch.setattr(pipeline.llm, "is_available", lambda: True)
    def _boom(*args, **kwargs):
        raise LLMClientError("model 'missing:99b' not found")
    monkeypatch.setattr(pipeline.llm, "generate", _boom)
    monkeypatch.setattr(pipeline.llm, "stream_generate", _boom)

    resp = pipeline.answer_question("What balance factor do AVL trees maintain?", model="missing:99b", use_llm=True)
    assert "unavailable" in resp.answer.lower()
    assert resp.is_grounded is True

    _, stream = pipeline.stream_answer_question("What balance factor do AVL trees maintain?", model="missing:99b", use_llm=True)
    assert "unavailable" in "".join(stream).lower()

    # Deletion cleans saved file, FAISS vectors, and SQLite row
    assert pipeline.delete_document(rec.doc_id) is True
    assert list(settings.upload_dir.glob(f"{rec.doc_id}_*")) == []
    assert pipeline.vector_store.total_chunks == 0
    assert db.get_document(rec.doc_id) is None


def test_groq_cloud_client_routing_and_streaming(tmp_path, monkeypatch):
    """Verify UnifiedLLMClient routes to Groq when configured and streams SSE chunks."""
    import json
    from rag.llm import GroqLLMClient, LLMClientError, UnifiedLLMClient
    from config.settings import settings

    monkeypatch.setattr(settings, "groq_api_key", "")
    client_no_key = UnifiedLLMClient(provider="auto")
    assert client_no_key.active_provider() == "ollama"

    captured = {}

    class _FakeResponse:
        def __init__(self, status_code=200, payload=None, lines=None):
            self.status_code = status_code
            self._payload = payload or {}
            self._lines = lines or []
            self.text = json.dumps(self._payload)

        def json(self):
            return self._payload

        def read(self):
            return self.text.encode("utf-8")

        def iter_lines(self):
            yield from self._lines

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class _FakeHttpxClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url, headers=None, json=None):
            captured["post_url"] = url
            captured["post_json"] = json
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": "BST search takes O(log n) [bst.txt, Page 1]."}}]},
            )

        def stream(self, method, url, headers=None, json=None):
            captured["stream_json"] = json
            lines = [
                'data: {"choices": [{"delta": {"content": "Hello "}}]}',
                'data: {"choices": [{"delta": {"content": "Groq!"}}]}',
                "data: [DONE]",
            ]
            return _FakeResponse(200, lines=lines)

    import rag.llm as llm_mod
    monkeypatch.setattr(llm_mod.httpx, "Client", _FakeHttpxClient)

    groq = GroqLLMClient(api_key="gsk_test_123", model="llama-3.1-8b-instant")
    router = UnifiedLLMClient(provider="auto", groq_client=groq)
    assert router.active_provider() == "groq"
    assert router.is_available() is True

    # Ollama tag should coerce to Groq model
    out = router.generate("sys", "usr", model="llmgpu:latest")
    assert "O(log n)" in out
    assert captured["post_json"]["model"] == "llama-3.1-8b-instant"

    streamed = "".join(router.stream_generate("sys", "usr"))
    assert streamed == "Hello Groq!"
    assert captured["stream_json"]["stream"] is True

    # Error response raises LLMClientError
    class _ErrorHttpxClient(_FakeHttpxClient):
        def post(self, url, headers=None, json=None):
            return _FakeResponse(401, {"error": {"message": "Invalid API Key"}})

    monkeypatch.setattr(llm_mod.httpx, "Client", _ErrorHttpxClient)
    try:
        router.generate("sys", "usr")
        assert False, "Expected LLMClientError for 401"
    except LLMClientError as exc:
        assert "Invalid API Key" in str(exc)
