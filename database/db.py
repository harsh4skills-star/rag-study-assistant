"""SQLite database manager for documents, chat history, quizzes, and learning history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config.settings import settings
from database.models import (
    ChatMessageRecord,
    DocumentRecord,
    LearningActivityRecord,
    QuizResultRecord,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Thread-safe lightweight SQLite wrapper."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path or settings.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables if they do not exist and seed default learner profile."""
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    preferred_language TEXT DEFAULT 'English',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    file_hash TEXT NOT NULL,
                    num_pages INTEGER DEFAULT 0,
                    chunk_count INTEGER DEFAULT 0,
                    extraction_status TEXT NOT NULL,
                    processing_status TEXT NOT NULL,
                    ocr_used INTEGER DEFAULT 0,
                    error_message TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    message TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    language TEXT DEFAULT 'English',
                    doc_filter TEXT DEFAULT 'ALL',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS quiz_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    total_questions INTEGER NOT NULL,
                    correct_answers INTEGER NOT NULL,
                    score_percent REAL NOT NULL,
                    details_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS learning_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    activity_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                INSERT OR IGNORE INTO users (user_id, display_name, preferred_language, created_at)
                VALUES (?, ?, ?, ?)
                """,
                ("default_student", "Student Learner", "English", _utc_now_iso()),
            )

    # --- Users ---
    def get_user(self, user_id: str = "default_student") -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            return dict(row) if row else {
                "user_id": user_id,
                "display_name": "Student Learner",
                "preferred_language": "English",
            }

    def update_user_profile(
        self, display_name: str, preferred_language: str, user_id: str = "default_student"
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (user_id, display_name, preferred_language, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    preferred_language = excluded.preferred_language
                """,
                (user_id, display_name.strip() or "Student Learner", preferred_language, _utc_now_iso()),
            )

    # --- Documents ---
    def upsert_document(self, doc: DocumentRecord) -> None:
        created = doc.created_at or _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, user_id, file_name, file_type, file_size, file_hash,
                    num_pages, chunk_count, extraction_status, processing_status,
                    ocr_used, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    num_pages = excluded.num_pages,
                    chunk_count = excluded.chunk_count,
                    extraction_status = excluded.extraction_status,
                    processing_status = excluded.processing_status,
                    ocr_used = excluded.ocr_used,
                    error_message = excluded.error_message
                """,
                (
                    doc.doc_id,
                    doc.user_id,
                    doc.file_name,
                    doc.file_type,
                    doc.file_size,
                    doc.file_hash,
                    doc.num_pages,
                    doc.chunk_count,
                    doc.extraction_status,
                    doc.processing_status,
                    1 if doc.ocr_used else 0,
                    doc.error_message,
                    created,
                ),
            )

    def get_document_by_hash(self, file_hash: str, user_id: str = "default_student") -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND user_id = ? LIMIT 1",
                (file_hash, user_id),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return self._row_to_doc(row) if row else None

    def list_documents(self, user_id: str = "default_student") -> List[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            user_id=row["user_id"],
            file_name=row["file_name"],
            file_type=row["file_type"],
            file_size=int(row["file_size"]),
            file_hash=row["file_hash"],
            num_pages=int(row["num_pages"]),
            chunk_count=int(row["chunk_count"]),
            extraction_status=row["extraction_status"],
            processing_status=row["processing_status"],
            ocr_used=bool(row["ocr_used"]),
            error_message=row["error_message"] or "",
            created_at=row["created_at"],
        )

    # --- Chat History ---
    def add_chat_message(self, msg: ChatMessageRecord) -> int:
        created = msg.created_at or _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_history (
                    user_id, session_id, role, message, citations_json, language, doc_filter, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.user_id,
                    msg.session_id,
                    msg.role,
                    msg.message,
                    json.dumps(msg.citations, ensure_ascii=False),
                    msg.language,
                    msg.doc_filter,
                    created,
                ),
            )
            return int(cur.lastrowid)

    def get_chat_history(
        self, session_id: str = "default", limit: int = 50, user_id: str = "default_student"
    ) -> List[ChatMessageRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_history
                WHERE user_id = ? AND session_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, session_id, limit),
            ).fetchall()
            rows = list(reversed(rows))
            return [
                ChatMessageRecord(
                    id=r["id"],
                    user_id=r["user_id"],
                    session_id=r["session_id"],
                    role=r["role"],
                    message=r["message"],
                    citations=json.loads(r["citations_json"] or "[]"),
                    language=r["language"],
                    doc_filter=r["doc_filter"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def clear_chat_history(self, session_id: str = "default", user_id: str = "default_student") -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM chat_history WHERE user_id = ? AND session_id = ?",
                (user_id, session_id),
            )

    # --- Quiz Results ---
    def save_quiz_result(self, result: QuizResultRecord) -> int:
        created = result.created_at or _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO quiz_results (
                    user_id, topic, difficulty, total_questions, correct_answers,
                    score_percent, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.user_id,
                    result.topic,
                    result.difficulty,
                    result.total_questions,
                    result.correct_answers,
                    result.score_percent,
                    json.dumps(result.details, ensure_ascii=False),
                    created,
                ),
            )
            return int(cur.lastrowid)

    def list_quiz_results(self, user_id: str = "default_student", limit: int = 30) -> List[QuizResultRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM quiz_results WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [
                QuizResultRecord(
                    id=r["id"],
                    user_id=r["user_id"],
                    topic=r["topic"],
                    difficulty=r["difficulty"],
                    total_questions=int(r["total_questions"]),
                    correct_answers=int(r["correct_answers"]),
                    score_percent=float(r["score_percent"]),
                    details=json.loads(r["details_json"] or "[]"),
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    # --- Learning History ---
    def log_activity(
        self,
        activity_type: str,
        title: str,
        metadata: Dict[str, Any] | None = None,
        user_id: str = "default_student",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO learning_history (user_id, activity_type, title, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    activity_type,
                    title,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_learning_history(
        self, user_id: str = "default_student", limit: int = 50
    ) -> List[LearningActivityRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM learning_history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [
                LearningActivityRecord(
                    id=r["id"],
                    user_id=r["user_id"],
                    activity_type=r["activity_type"],
                    title=r["title"],
                    metadata=json.loads(r["metadata_json"] or "{}"),
                    created_at=r["created_at"],
                )
                for r in rows
            ]
