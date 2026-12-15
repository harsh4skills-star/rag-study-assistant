"""Chat service managing grounded Q&A, quick prompts, and SQLite conversation history."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

from database.db import DatabaseManager
from database.models import ChatMessageRecord
from rag.pipeline import RAGPipeline, RAGResponse


QUICK_STUDY_PROMPTS = [
    "Explain this topic clearly with key takeaways.",
    "Summarize this chapter concisely.",
    "What are the most important points for exams?",
    "Explain this in simple English.",
    "Explain this in Hindi with key technical terms.",
    "Give real-world examples of this concept.",
    "Compare the two main concepts discussed here.",
]


class StudyChatService:
    """High-level conversational assistant backed by RAGPipeline and SQLite."""

    def __init__(self, pipeline: RAGPipeline, db: DatabaseManager) -> None:
        self.pipeline = pipeline
        self.db = db

    def get_history(
        self, session_id: str = "default", user_id: str = "default_student", limit: int = 40
    ) -> List[ChatMessageRecord]:
        return self.db.get_chat_history(session_id=session_id, limit=limit, user_id=user_id)

    def clear_history(self, session_id: str = "default", user_id: str = "default_student") -> None:
        self.db.clear_chat_history(session_id=session_id, user_id=user_id)

    def ask(
        self,
        query: str,
        session_id: str = "default",
        user_id: str = "default_student",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        top_k: int | None = None,
        model: str | None = None,
        use_llm: bool = True,
    ) -> RAGResponse:
        """Execute a grounded RAG turn and persist both user and assistant messages."""
        prior = self.get_history(session_id=session_id, user_id=user_id, limit=12)
        history_turns: List[Dict[str, str]] = [
            {"role": m.role, "content": m.message} for m in prior
        ]

        doc_filter_label = ",".join(doc_ids_filter) if doc_ids_filter else "ALL"
        self.db.add_chat_message(
            ChatMessageRecord(
                user_id=user_id,
                session_id=session_id,
                role="user",
                message=query,
                language=language,
                doc_filter=doc_filter_label,
            )
        )

        response = self.pipeline.answer_question(
            query=query,
            doc_ids_filter=doc_ids_filter,
            chat_history=history_turns,
            language=language,
            top_k=top_k,
            model=model,
            use_llm=use_llm,
        )

        citations_payload = [c.to_dict() for c in response.citations]
        self.db.add_chat_message(
            ChatMessageRecord(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                message=response.answer,
                citations=citations_payload,
                language=response.language,
                doc_filter=doc_filter_label,
            )
        )
        self.db.log_activity(
            activity_type="chat",
            title=query[:80],
            metadata={"grounded": response.is_grounded, "max_score": round(response.max_score, 3)},
            user_id=user_id,
        )
        return response

    def prepare_stream_ask(
        self,
        query: str,
        session_id: str = "default",
        user_id: str = "default_student",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        top_k: int | None = None,
        model: str | None = None,
        use_llm: bool = True,
    ) -> Tuple[Dict[str, Any], Iterator[str]]:
        """Start streaming grounded QA and persist turns once stream completes."""
        prior = self.get_history(session_id=session_id, user_id=user_id, limit=8)
        history_turns: List[Dict[str, str]] = [
            {"role": m.role, "content": m.message} for m in prior
        ]
        doc_filter_label = ",".join(doc_ids_filter) if doc_ids_filter else "ALL"
        self.db.add_chat_message(
            ChatMessageRecord(
                user_id=user_id,
                session_id=session_id,
                role="user",
                message=query,
                language=language,
                doc_filter=doc_filter_label,
            )
        )

        meta, raw_stream = self.pipeline.stream_answer_question(
            query=query,
            doc_ids_filter=doc_ids_filter,
            chat_history=history_turns,
            language=language,
            top_k=top_k,
            model=model,
            use_llm=use_llm,
        )

        def _persisting_stream() -> Iterator[str]:
            chunks_out: List[str] = []
            for token in raw_stream:
                chunks_out.append(token)
                yield token
            full_answer = "".join(chunks_out).strip()
            citations_payload = [c.to_dict() for c in meta["citations"]]
            self.db.add_chat_message(
                ChatMessageRecord(
                    user_id=user_id,
                    session_id=session_id,
                    role="assistant",
                    message=full_answer,
                    citations=citations_payload,
                    language=meta["language"],
                    doc_filter=doc_filter_label,
                )
            )
            self.db.log_activity(
                activity_type="chat",
                title=query[:80],
                metadata={"grounded": meta["is_grounded"], "max_score": round(meta["max_score"], 3)},
                user_id=user_id,
            )

        return meta, _persisting_stream()
