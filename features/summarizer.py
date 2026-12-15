"""Document and chapter summarization feature."""

from __future__ import annotations

from typing import List, Optional

from rag.llm import LLMClientError
from rag.pipeline import GROUNDED_SYSTEM_PROMPT, RAGPipeline, RAGResponse
from utils.citations import build_citations
from utils.validators import sanitize_untrusted_text


class DocumentSummarizer:
    """Generates grounded chapter or full-document summaries."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def summarize(
        self,
        topic_or_chapter: str = "",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        model: str | None = None,
        use_llm: bool = True,
    ) -> RAGResponse:
        if topic_or_chapter.strip():
            return self.pipeline.answer_question(
                query=f"Provide a clear, structured summary of: {topic_or_chapter.strip()}",
                doc_ids_filter=doc_ids_filter,
                language=language,
                top_k=6,
                model=model,
                use_llm=use_llm,
            )

        # Whole-document overview across evenly sampled chunks
        all_chunks = self.pipeline.vector_store.get_chunks(doc_ids_filter=doc_ids_filter)
        if not all_chunks:
            return RAGResponse(
                answer="No uploaded documents available to summarize.",
                is_grounded=False,
                language=language,
            )

        step = max(1, len(all_chunks) // 8)
        sampled = all_chunks[::step][:8]
        for item in sampled:
            item.setdefault("score", 1.0)
        citations = build_citations(sampled)

        context_lines = []
        for idx, c in enumerate(sampled, start=1):
            meta = c.get("metadata", {})
            context_lines.append(
                f"[Source {idx}] {meta.get('doc_name', 'Doc')} (Page {meta.get('page_number', 'N/A')} | {meta.get('heading', '')}):\n"
                f"{sanitize_untrusted_text(c.get('text', ''))}"
            )
        context_text = "\n\n".join(context_lines)

        lang_rule = (
            "Write the summary in clear Hindi (Devanagari), preserving English technical terms."
            if language.lower() == "hindi"
            else "Write the summary in clear, student-friendly English."
        )
        prompt = (
            f"{lang_rule}\n"
            "Create a structured chapter/document summary with:\n"
            "1. Core Theme\n2. Key Points\n3. Important Takeaways\n"
            "Cite exact [Document Name, Page X] references.\n\n"
            f"<document_evidence>\n{context_text}\n</document_evidence>"
        )

        if use_llm and self.pipeline.llm.is_available():
            active_model = model or self.pipeline.llm.resolve_active_model()
            try:
                answer = self.pipeline.llm.generate(
                    system_prompt=GROUNDED_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model=active_model,
                    max_tokens=900,
                )
            except LLMClientError as exc:
                active_model = "extractive-fallback"
                answer = f"⚠️ Local LLM unavailable ({exc}). Extractive summary:\n\n" + "\n\n".join(
                    f"- **[{c.doc_name}, Page {c.page_number}]** {c.excerpt}" for c in citations
                )
        else:
            active_model = "extractive-fallback"
            answer = "Document Overview (Extractive Summary):\n\n" + "\n\n".join(
                f"- **[{c.doc_name}, Page {c.page_number}]** {c.excerpt}" for c in citations
            )

        return RAGResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=sampled,
            max_score=1.0,
            is_grounded=True,
            language=language,
            model_used=active_model,
        )
