"""Multiple-choice question (MCQ) generator grounded in uploaded documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import settings
from document_processing.text_cleaner import split_sentences
from rag.llm import LLMClientError
from rag.pipeline import GROUNDED_SYSTEM_PROMPT, RAGPipeline
from utils.helpers import extract_json_from_llm
from utils.validators import sanitize_untrusted_text


@dataclass
class MCQItem:
    """Structured MCQ item with verified source reference."""

    question: str
    options: List[str]
    correct_answer: str
    explanation: str
    source_reference: str
    difficulty: str = "Medium"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "options": self.options,
            "correct_answer": self.correct_answer,
            "explanation": self.explanation,
            "source_reference": self.source_reference,
            "difficulty": self.difficulty,
        }


class MCQGenerator:
    """Generates difficulty-calibrated MCQs from document chunks."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def generate_mcqs(
        self,
        num_questions: int = 5,
        difficulty: str = "Medium",
        topic: str = "",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        model: str | None = None,
        use_llm: bool = True,
    ) -> List[MCQItem]:
        """Generate `num_questions` MCQs with 4 options, answer, explanation, and citation."""
        num_questions = max(1, min(int(num_questions), 15))
        if topic.strip():
            chunks = self.pipeline.retriever.retrieve(
                query=topic.strip(),
                top_k=min(10, max(5, num_questions)),
                doc_ids_filter=doc_ids_filter,
            )["chunks"]
        else:
            all_chunks = self.pipeline.vector_store.get_chunks(doc_ids_filter=doc_ids_filter)
            step = max(1, len(all_chunks) // max(num_questions, 6))
            chunks = all_chunks[::step][: max(num_questions, 6)]

        if not chunks:
            return []

        context_lines = []
        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {})
            context_lines.append(
                f"[Source {idx}] {meta.get('doc_name', 'Doc')}, Page {meta.get('page_number', 'N/A')} ({meta.get('heading', '')}):\n"
                f"{sanitize_untrusted_text(ch.get('text', ''))}"
            )
        context_block = "\n\n".join(context_lines)[: min(settings.max_context_chars, 4200)]

        difficulty_guide = {
            "Easy": "Direct recall of definitions, key terms, and stated facts.",
            "Medium": "Conceptual understanding, relationships, and cause-effect reasoning.",
            "Hard": "Application, comparison, edge cases, and multi-step inference from the text.",
        }.get(difficulty, "Conceptual understanding.")

        lang_rule = (
            "Write questions, options, and explanations in Hindi (Devanagari), preserving English technical terms where needed."
            if language.lower() == "hindi"
            else "Write everything in clear academic English."
        )

        prompt = (
            f"Generate exactly {num_questions} concise multiple-choice questions at **{difficulty}** difficulty ({difficulty_guide}).\n"
            f"Language: {lang_rule}\n"
            "Return ONLY a valid JSON array where each element is an object with exact keys:\n"
            '- "question": string\n'
            '- "options": array of 4 concise distinct strings\n'
            '- "correct_answer": string (exact match to one item in "options")\n'
            '- "explanation": 1 concise sentence explaining why it is correct\n'
            '- "source_reference": string like "DocumentName.pdf, Page 2"\n\n'
            f"<document_evidence>\n{context_block}\n</document_evidence>"
        )

        parsed_items: List[MCQItem] = []
        if use_llm and self.pipeline.llm.is_available():
            active_model = model or self.pipeline.llm.resolve_active_model()
            try:
                raw = self.pipeline.llm.generate(
                    system_prompt=GROUNDED_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model=active_model,
                    temperature=0.2,
                    max_tokens=min(1200, max(450, num_questions * 160)),
                )
                data = extract_json_from_llm(raw)
                if isinstance(data, dict) and "questions" in data:
                    data = data["questions"]
                if isinstance(data, list):
                    parsed_items = self._normalize_mcqs(data, difficulty, chunks)
            except LLMClientError:
                parsed_items = []

        if not parsed_items:
            parsed_items = self._fallback_mcqs(chunks, num_questions, difficulty)

        self.pipeline.db.log_activity(
            activity_type="mcq",
            title=f"Generated {len(parsed_items)} {difficulty} MCQs",
            metadata={"topic": topic or "All", "count": len(parsed_items)},
        )
        return parsed_items[:num_questions]

    @staticmethod
    def _normalize_mcqs(raw_list: List[Any], difficulty: str, chunks: List[Dict[str, Any]]) -> List[MCQItem]:
        items: List[MCQItem] = []
        default_meta = chunks[0].get("metadata", {}) if chunks else {}
        default_ref = f"{default_meta.get('doc_name', 'Document')}, Page {default_meta.get('page_number', 'N/A')}"

        for obj in raw_list:
            if not isinstance(obj, dict):
                continue
            question = str(obj.get("question", "")).strip()
            options = obj.get("options", [])
            if isinstance(options, dict):
                options = [options[k] for k in sorted(options.keys())]
            if not question or not isinstance(options, list) or len(options) < 4:
                continue
            clean_opts = []
            for o in options:
                s = str(o).strip()
                if s and s not in clean_opts:
                    clean_opts.append(s)
                if len(clean_opts) == 4:
                    break
            if len(clean_opts) < 4:
                continue
            correct = str(obj.get("correct_answer", "")).strip()
            if correct not in clean_opts:
                # Handle letter answers like "A", "B", "C", "D"
                letter_map = {"A": 0, "B": 1, "C": 2, "D": 3}
                idx = letter_map.get(correct.upper()[:1])
                correct = clean_opts[idx] if idx is not None else clean_opts[0]
            explanation = str(obj.get("explanation", "")).strip() or "Derived directly from the uploaded study material."
            source_ref = str(obj.get("source_reference", "")).strip() or default_ref
            items.append(
                MCQItem(
                    question=question,
                    options=clean_opts,
                    correct_answer=correct,
                    explanation=explanation,
                    source_reference=source_ref,
                    difficulty=difficulty,
                )
            )
        return items

    @staticmethod
    def _fallback_mcqs(chunks: List[Dict[str, Any]], num_questions: int, difficulty: str) -> List[MCQItem]:
        """Deterministic fallback MCQ builder using extracted sentences when LLM JSON is unavailable."""
        items: List[MCQItem] = []
        for idx, ch in enumerate(chunks):
            if len(items) >= num_questions:
                break
            meta = ch.get("metadata", {})
            ref = f"{meta.get('doc_name', 'Document')}, Page {meta.get('page_number', 'N/A')}"
            sents = [s for s in split_sentences(ch.get("text", "")) if 15 <= len(s) <= 260]
            if not sents:
                continue
            fact = sents[0]
            heading = str(meta.get("heading") or "this topic")
            other_facts = [
                f"An unrelated statement not supported in {meta.get('doc_name', 'the text')}.",
                "It ignores all source metadata and relies exclusively on random guessing.",
                "None of the statements described in the study material apply.",
            ]
            options = [fact] + other_facts
            # Rotate option position deterministically
            shift = idx % 4
            options = options[shift:] + options[:shift]
            items.append(
                MCQItem(
                    question=f"According to {ref} ({heading}), which statement is accurate?",
                    options=options,
                    correct_answer=fact,
                    explanation=f"This statement appears verbatim in {ref}.",
                    source_reference=ref,
                    difficulty=difficulty,
                )
            )
        return items
