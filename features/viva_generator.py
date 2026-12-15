"""Viva / oral examination question-answer generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import settings
from rag.llm import LLMClientError
from rag.pipeline import GROUNDED_SYSTEM_PROMPT, RAGPipeline
from utils.helpers import extract_json_from_llm
from utils.validators import sanitize_untrusted_text


VIVA_CATEGORIES = ["Mixed (All Levels)", "Basic", "Intermediate", "Advanced", "Technical"]


@dataclass
class VivaQuestion:
    """Single viva question with model answer, explanation, level, and source reference."""

    level: str
    question: str
    answer: str
    explanation: str
    source_reference: str


class VivaGenerator:
    """Generates oral exam / viva-voce questions grounded in study documents."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def generate_viva(
        self,
        level: str = "Mixed (All Levels)",
        num_questions: int = 6,
        topic: str = "",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        model: str | None = None,
        use_llm: bool = True,
    ) -> List[VivaQuestion]:
        num_questions = max(1, min(int(num_questions), 12))
        if topic.strip():
            chunks = self.pipeline.retriever.retrieve(
                query=topic.strip(),
                top_k=8,
                doc_ids_filter=doc_ids_filter,
            )["chunks"]
        else:
            all_chunks = self.pipeline.vector_store.get_chunks(doc_ids_filter=doc_ids_filter)
            step = max(1, len(all_chunks) // 8)
            chunks = all_chunks[::step][:8]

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

        lang_rule = (
            "Write questions, answers, and explanations in Hindi (Devanagari), preserving English technical terminology."
            if language.lower() == "hindi"
            else "Write everything in clear academic English."
        )
        level_instruction = (
            "Include a balanced mix of Basic, Intermediate, Advanced, and Technical questions."
            if level.startswith("Mixed")
            else f"All questions must be at **{level}** viva level."
        )

        prompt = (
            f"Generate {num_questions} concise oral viva-voce exam questions and model answers.\n"
            f"{level_instruction}\n"
            f"Language: {lang_rule}\n"
            "Return ONLY a valid JSON array of objects with keys:\n"
            '- "level": "Basic" | "Intermediate" | "Advanced" | "Technical"\n'
            '- "question": string\n'
            '- "answer": concise crisp oral answer (1-2 sentences)\n'
            '- "explanation": concise supporting explanation (1-2 sentences)\n'
            '- "source_reference": string like "DocumentName.pdf, Page 3"\n\n'
            f"<document_evidence>\n{context_block}\n</document_evidence>"
        )

        items: List[VivaQuestion] = []
        if use_llm and self.pipeline.llm.is_available():
            active_model = model or self.pipeline.llm.resolve_active_model()
            try:
                raw = self.pipeline.llm.generate(
                    system_prompt=GROUNDED_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model=active_model,
                    max_tokens=min(1100, max(450, num_questions * 160)),
                )
                data = extract_json_from_llm(raw)
                if isinstance(data, dict) and "questions" in data:
                    data = data["questions"]
                if isinstance(data, list):
                    default_meta = chunks[0].get("metadata", {})
                    default_ref = f"{default_meta.get('doc_name', 'Doc')}, Page {default_meta.get('page_number', 'N/A')}"
                    for obj in data:
                        if not isinstance(obj, dict):
                            continue
                        q = str(obj.get("question", "")).strip()
                        a = str(obj.get("answer", "")).strip()
                        if not q or not a:
                            continue
                        items.append(
                            VivaQuestion(
                                level=str(obj.get("level", level if not level.startswith("Mixed") else "Technical")),
                                question=q,
                                answer=a,
                                explanation=str(obj.get("explanation", "")).strip() or a,
                                source_reference=str(obj.get("source_reference", "")).strip() or default_ref,
                            )
                        )
            except LLMClientError:
                items = []

        if not items:
            # Extractive fallback
            tiers = ["Basic", "Intermediate", "Advanced", "Technical"]
            for idx, ch in enumerate(chunks[:num_questions]):
                meta = ch.get("metadata", {})
                ref = f"{meta.get('doc_name', 'Doc')}, Page {meta.get('page_number', 'N/A')}"
                heading = str(meta.get("heading") or "Core Concept")
                tier = tiers[idx % 4] if level.startswith("Mixed") else level
                items.append(
                    VivaQuestion(
                        level=tier,
                        question=f"Explain the core idea behind '{heading}' as presented in your notes.",
                        answer=ch.get("text", "")[:280].strip(),
                        explanation=f"Grounded in {ref}.",
                        source_reference=ref,
                    )
                )

        self.pipeline.db.log_activity(
            activity_type="viva",
            title=f"Generated {len(items)} {level} Viva Questions",
            metadata={"topic": topic or "All", "count": len(items)},
        )
        return items[:num_questions]
