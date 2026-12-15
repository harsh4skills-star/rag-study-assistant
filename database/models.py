"""Dataclass models for SQLite persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DocumentRecord:
    """Metadata record for an uploaded and processed study document."""

    doc_id: str
    file_name: str
    file_type: str
    file_size: int
    file_hash: str
    num_pages: int = 0
    chunk_count: int = 0
    extraction_status: str = "Pending"
    processing_status: str = "Queued"
    ocr_used: bool = False
    error_message: str = ""
    user_id: str = "default_student"
    created_at: str = ""


@dataclass
class ChatMessageRecord:
    """Single conversation turn stored in SQLite."""

    session_id: str
    role: str
    message: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    language: str = "English"
    doc_filter: str = "ALL"
    user_id: str = "default_student"
    created_at: str = ""
    id: Optional[int] = None


@dataclass
class QuizResultRecord:
    """Completed interactive quiz attempt record."""

    topic: str
    difficulty: str
    total_questions: int
    correct_answers: int
    score_percent: float
    details: List[Dict[str, Any]] = field(default_factory=list)
    user_id: str = "default_student"
    created_at: str = ""
    id: Optional[int] = None


@dataclass
class LearningActivityRecord:
    """Tracks study milestones (notes, MCQs, viva, quizzes, chats)."""

    activity_type: str
    title: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    user_id: str = "default_student"
    created_at: str = ""
    id: Optional[int] = None
