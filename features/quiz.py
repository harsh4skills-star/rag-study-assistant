"""Interactive quiz evaluation, scoring, and SQLite performance reporting."""

from __future__ import annotations

from typing import Any, Dict, List

from database.db import DatabaseManager
from database.models import QuizResultRecord
from features.mcq_generator import MCQItem


class QuizEngine:
    """Evaluates user answers against generated MCQs and persists quiz reports."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def evaluate_quiz(
        self,
        questions: List[MCQItem],
        user_answers: Dict[int, str],
        topic: str = "General Study",
        difficulty: str = "Medium",
        user_id: str = "default_student",
        save_result: bool = True,
    ) -> Dict[str, Any]:
        """Score a completed quiz and generate a detailed performance breakdown."""
        total = len(questions)
        correct_count = 0
        details: List[Dict[str, Any]] = []

        for idx, q in enumerate(questions):
            selected = user_answers.get(idx, "")
            is_correct = selected == q.correct_answer
            if is_correct:
                correct_count += 1
            details.append(
                {
                    "index": idx + 1,
                    "question": q.question,
                    "selected_answer": selected or "Not answered",
                    "correct_answer": q.correct_answer,
                    "is_correct": is_correct,
                    "explanation": q.explanation,
                    "source_reference": q.source_reference,
                }
            )

        score_percent = round((correct_count / total) * 100.0, 2) if total > 0 else 0.0
        if score_percent >= 85:
            grade = "Excellent"
        elif score_percent >= 70:
            grade = "Good"
        elif score_percent >= 50:
            grade = "Needs Review"
        else:
            grade = "Requires Focused Revision"

        if save_result and total > 0:
            self.db.save_quiz_result(
                QuizResultRecord(
                    user_id=user_id,
                    topic=topic or "General Study",
                    difficulty=difficulty,
                    total_questions=total,
                    correct_answers=correct_count,
                    score_percent=score_percent,
                    details=details,
                )
            )
            self.db.log_activity(
                activity_type="quiz",
                title=f"Quiz ({topic or 'General'}): {score_percent:.0f}%",
                metadata={"correct": correct_count, "total": total, "difficulty": difficulty},
                user_id=user_id,
            )

        return {
            "total_questions": total,
            "correct_answers": correct_count,
            "incorrect_answers": total - correct_count,
            "score_percent": score_percent,
            "grade": grade,
            "details": details,
        }
