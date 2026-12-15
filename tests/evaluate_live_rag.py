"""End-to-end live Ollama evaluation & integration benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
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


def run_evaluation() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db = DatabaseManager(db_path=tmp_path / "eval_live.db")
        store = FaissVectorStore(store_dir=tmp_path / "eval_live_vec")
        pipeline = RAGPipeline(db=db, vector_store=store)

        sample_corpus = {
            "rag_architecture.txt": (
                b"Retrieval-Augmented Generation (RAG) reduces LLM hallucinations by grounding responses in external documents.\n\n"
                b"The RAG pipeline consists of document ingestion, semantic chunking, dense embedding generation using all-MiniLM-L6-v2 (384 dimensions), "
                b"FAISS vector indexing, hybrid semantic plus BM25 retrieval, and grounded generation via local Ollama models.\n\n"
                b"Metadata such as document name, page number, and section heading are attached to every chunk for verifiable source citations."
            ),
            "nlp_foundations.txt": (
                b"Tokenization splits text into words or sentences using tools like NLTK Punkt and spaCy.\n\n"
                b"Cosine similarity measures the angle between L2-normalized embedding vectors, producing scores between 0 and 1 for non-negative normalized embeddings."
            ),
        }

        for fname, content in sample_corpus.items():
            pipeline.ingest_document(content, fname, save_raw_copy=False)

        ollama_online = pipeline.llm.is_available()
        active_model = pipeline.llm.resolve_active_model() if ollama_online else "offline"

        # 1. Retrieval Benchmark (5 verified queries)
        queries = [
            ("How does RAG reduce LLM hallucinations?", "rag_architecture.txt", ["hallucinations", "external documents"]),
            ("What embedding model and dimension are used in the RAG pipeline?", "rag_architecture.txt", ["all-MiniLM-L6-v2", "384"]),
            ("What metadata is attached to every chunk?", "rag_architecture.txt", ["page number", "document name"]),
            ("Which NLP libraries are used for tokenization?", "nlp_foundations.txt", ["NLTK", "spaCy"]),
            ("What does cosine similarity measure?", "nlp_foundations.txt", ["angle", "embedding"]),
        ]

        chat = StudyChatService(pipeline=pipeline, db=db)
        hits_at_3 = 0
        mrr = 0.0
        faithful_count = 0
        qa_results = []

        for q, expected_doc, expected_terms in queries:
            resp = chat.ask(q, language="English", use_llm=ollama_online)
            docs = [c.doc_name for c in resp.citations]
            if expected_doc in docs[:3]:
                hits_at_3 += 1
                mrr += 1.0 / (docs[:3].index(expected_doc) + 1)
            ans_lower = resp.answer.lower()
            term_match = any(t.lower() in ans_lower for t in expected_terms)
            if resp.is_grounded and term_match:
                faithful_count += 1
            qa_results.append(
                {
                    "query": q,
                    "grounded": resp.is_grounded,
                    "max_score": round(resp.max_score, 3),
                    "top_doc": docs[0] if docs else None,
                    "latency_ms": round(resp.latency_ms, 1),
                    "answer_preview": resp.answer[:220],
                }
            )

        # 2. Hindi Multilingual Test
        hindi_resp = chat.ask("Explain RAG pipeline in Hindi", language="Hindi", use_llm=ollama_online)

        # 3. Irrelevant Question Refusal Test
        irrel_resp = chat.ask("What is the boiling point of liquid nitrogen on Mars?", use_llm=ollama_online)

        # 4. Notes, MCQ, Quiz, Viva
        notes_gen = NotesGenerator(pipeline)
        notes_md, notes_cits = notes_gen.generate_notes("Exam-Oriented Notes", "RAG pipeline", use_llm=ollama_online)
        docx_bytes = notes_gen.export_docx_bytes("RAG Notes", notes_md, notes_cits)
        pdf_bytes = notes_gen.export_pdf_bytes("RAG Notes", notes_md, notes_cits)

        mcq_gen = MCQGenerator(pipeline)
        mcqs = mcq_gen.generate_mcqs(num_questions=3, difficulty="Medium", topic="RAG", use_llm=ollama_online)
        quiz_engine = QuizEngine(db)
        quiz_report = quiz_engine.evaluate_quiz(
            mcqs, {i: m.correct_answer for i, m in enumerate(mcqs)}, topic="RAG", difficulty="Medium"
        )

        viva_gen = VivaGenerator(pipeline)
        viva = viva_gen.generate_viva(level="Mixed (All Levels)", num_questions=3, use_llm=ollama_online)

        summary = {
            "ollama_online": ollama_online,
            "active_model": active_model,
            "recall_at_3": round(hits_at_3 / len(queries), 3),
            "mrr": round(mrr / len(queries), 3),
            "faithfulness_rate": round(faithful_count / len(queries), 3),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in qa_results) / len(qa_results), 1),
            "hindi_grounded": hindi_resp.is_grounded,
            "hindi_has_devanagari": any("\u0900" <= ch <= "\u097F" for ch in hindi_resp.answer),
            "hindi_preview": hindi_resp.answer[:200],
            "irrelevant_refused": not irrel_resp.is_grounded,
            "notes_len": len(notes_md),
            "docx_bytes": len(docx_bytes),
            "pdf_bytes": len(pdf_bytes),
            "mcq_count": len(mcqs),
            "quiz_score_percent": quiz_report["score_percent"],
            "viva_count": len(viva),
            "qa_samples": qa_results,
        }
        return summary


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps(result, indent=2, ensure_ascii=False))
