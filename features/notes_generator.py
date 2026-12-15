"""Study notes generator with PDF and DOCX export."""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from config.settings import settings
from rag.llm import LLMClientError
from rag.pipeline import GROUNDED_SYSTEM_PROMPT, RAGPipeline
from utils.citations import Citation, build_citations
from utils.validators import sanitize_filename, sanitize_untrusted_text


NOTE_TYPES: Dict[str, str] = {
    "Short Notes": "Concise bullet-point revision notes capturing essential facts only.",
    "Detailed Notes": "Comprehensive study notes with clear headings, subpoints, and explanations.",
    "Chapter Summaries": "Structured chapter-by-chapter synthesis highlighting main arguments and conclusions.",
    "Important Definitions": "Glossary-style list of key terms and their exact definitions from the material.",
    "Key Concepts": "Core principles, formulas/mechanisms, and conceptual relationships.",
    "Exam-Oriented Notes": "High-yield exam revision notes: likely questions, definitions, comparisons, and memory cues.",
}


class NotesGenerator:
    """Generates structured study notes from indexed documents and exports PDF/DOCX."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    def _prepare_notes(
        self,
        note_type: str,
        topic: str,
        doc_ids_filter: Optional[List[str]],
        language: str,
    ) -> Tuple[Optional[str], List[Citation]]:
        if topic.strip():
            retrieval = self.pipeline.retriever.retrieve(
                query=topic.strip(),
                top_k=6,
                doc_ids_filter=doc_ids_filter,
            )
            chunks = retrieval["chunks"]
        else:
            all_chunks = self.pipeline.vector_store.get_chunks(doc_ids_filter=doc_ids_filter)
            step = max(1, len(all_chunks) // 7)
            chunks = all_chunks[::step][:7]
            for c in chunks:
                c.setdefault("score", 1.0)

        if not chunks:
            return None, []

        citations = build_citations(chunks)
        context_parts = []
        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {})
            context_parts.append(
                f"[Source {idx}] {meta.get('doc_name', 'Document')} | Page {meta.get('page_number', 'N/A')} | {meta.get('heading', '')}\n"
                f"{sanitize_untrusted_text(ch.get('text', ''))}"
            )
        context_block = "\n\n---\n\n".join(context_parts)[: min(settings.max_context_chars, 4800)]

        style_desc = NOTE_TYPES.get(note_type, NOTE_TYPES["Short Notes"])
        lang_instruction = (
            "Write the notes in Hindi (Devanagari script), keeping important technical terms in English."
            if language.lower() == "hindi"
            else "Write the notes in clean, concise, well-formatted Markdown in English."
        )

        user_prompt = (
            f"Task: Generate **{note_type}** ({style_desc}).\n"
            f"Topic focus: {topic.strip() or 'Full selected study material'}\n"
            f"Language: {lang_instruction}\n\n"
            "Requirements:\n"
            "- Rely strictly on <document_evidence>.\n"
            "- Organize with Markdown headings (##, ###) and concise bullet points.\n"
            "- Cite [Document Name, Page X] next to major facts.\n\n"
            f"<document_evidence>\n{context_block}\n</document_evidence>"
        )
        return user_prompt, citations

    def generate_notes(
        self,
        note_type: str = "Short Notes",
        topic: str = "",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        model: str | None = None,
        use_llm: bool = True,
    ) -> Tuple[str, List[Citation]]:
        """Generate notes grounded in uploaded documents."""
        user_prompt, citations = self._prepare_notes(note_type, topic, doc_ids_filter, language)
        if user_prompt is None:
            return "No relevant document content found. Please upload and index study materials first.", []

        if use_llm and self.pipeline.llm.is_available():
            active_model = model or self.pipeline.llm.resolve_active_model()
            try:
                notes_md = self.pipeline.llm.generate(
                    system_prompt=GROUNDED_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    model=active_model,
                    max_tokens=800,
                )
            except LLMClientError as exc:
                lines = [f"# {note_type}", f"> ⚠️ LLM unavailable ({exc}); showing grounded passages.", ""]
                for c in citations:
                    lines.append(f"## {c.heading} ({c.doc_name}, Page {c.page_number})")
                    lines.append(f"- {c.excerpt}")
                    lines.append("")
                notes_md = "\n".join(lines)
        else:
            lines = [f"# {note_type}", ""]
            for c in citations:
                lines.append(f"## {c.heading} ({c.doc_name}, Page {c.page_number})")
                lines.append(f"- {c.excerpt}")
                lines.append("")
            notes_md = "\n".join(lines)

        self.pipeline.db.log_activity(
            activity_type="notes",
            title=f"{note_type}: {topic.strip() or 'All Docs'}",
            metadata={"note_type": note_type, "language": language},
        )
        return notes_md, citations

    def prepare_notes_stream(
        self,
        note_type: str = "Short Notes",
        topic: str = "",
        doc_ids_filter: Optional[List[str]] = None,
        language: str = "English",
        model: str | None = None,
        use_llm: bool = True,
    ) -> Tuple[List[Citation], Iterator[str]]:
        """Return (citations, streaming_token_iterator) for live Notes generation."""
        user_prompt, citations = self._prepare_notes(note_type, topic, doc_ids_filter, language)
        if user_prompt is None:
            def _empty():
                yield "No relevant document content found. Please upload and index study materials first."
            return [], _empty()

        if use_llm and self.pipeline.llm.is_available():
            active_model = model or self.pipeline.llm.resolve_active_model()
            def _logged():
                emitted = False
                try:
                    raw_stream = self.pipeline.llm.stream_generate(
                        system_prompt=GROUNDED_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        model=active_model,
                        max_tokens=800,
                    )
                    for tok in raw_stream:
                        emitted = True
                        yield tok
                    self.pipeline.db.log_activity(
                        activity_type="notes",
                        title=f"{note_type}: {topic.strip() or 'All Docs'}",
                        metadata={"note_type": note_type, "language": language},
                    )
                except LLMClientError as exc:
                    if not emitted:
                        yield f"# {note_type}\n> ⚠️ LLM unavailable ({exc}); showing grounded passages.\n\n"
                        for c in citations:
                            yield f"## {c.heading} ({c.doc_name}, Page {c.page_number})\n- {c.excerpt}\n\n"
                    else:
                        yield f"\n\n⚠️ Stream interrupted: {exc}"
            return citations, _logged()

        lines = [f"# {note_type}", ""]
        for c in citations:
            lines.append(f"## {c.heading} ({c.doc_name}, Page {c.page_number})")
            lines.append(f"- {c.excerpt}")
            lines.append("")
        fallback = "\n".join(lines)
        def _fb():
            yield fallback
        return citations, _fb()

    @staticmethod
    def export_docx_bytes(title: str, notes_markdown: str, citations: Optional[List[Citation]] = None) -> bytes:
        """Convert Markdown notes to DOCX bytes."""
        doc = Document()
        doc.add_heading(title, level=0)
        doc.add_paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        for raw_line in notes_markdown.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("### "):
                doc.add_heading(line[4:].strip(), level=3)
            elif line.startswith("## "):
                doc.add_heading(line[3:].strip(), level=2)
            elif line.startswith("# "):
                doc.add_heading(line[2:].strip(), level=1)
            elif line.startswith(("- ", "* ")):
                clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line[2:].strip())
                doc.add_paragraph(clean, style="List Bullet")
            else:
                clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
                doc.add_paragraph(clean)

        if citations:
            doc.add_heading("Source References", level=2)
            for idx, c in enumerate(citations, start=1):
                doc.add_paragraph(
                    f"[{idx}] {c.doc_name} (Page {c.page_number} | {c.heading}): {c.excerpt}",
                    style="List Number",
                )

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    @staticmethod
    def _get_pdf_font_name() -> str:
        """Register a Unicode TTF font (supporting English + Hindi Devanagari) if present."""
        font_alias = "StudyUnicode"
        if font_alias in pdfmetrics.getRegisteredFontNames():
            return font_alias
        candidates = [
            (r"C:\Windows\Fonts\ARIALUNI.TTF", None),
            (r"C:\Windows\Fonts\Nirmala.ttc", 0),
            ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf", None),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None),
        ]
        for fpath, sub_idx in candidates:
            if Path(fpath).exists():
                try:
                    kwargs = {"subfontIndex": sub_idx} if sub_idx is not None else {}
                    pdfmetrics.registerFont(TTFont(font_alias, fpath, **kwargs))
                    return font_alias
                except Exception:
                    continue
        return "Helvetica"

    @staticmethod
    def export_pdf_bytes(title: str, notes_markdown: str, citations: Optional[List[Citation]] = None) -> bytes:
        """Convert Markdown notes to PDF bytes using ReportLab with Unicode font support."""
        buf = io.BytesIO()
        pdf = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=0.75 * inch,
            rightMargin=0.75 * inch,
            topMargin=0.75 * inch,
            bottomMargin=0.75 * inch,
        )
        font_name = NotesGenerator._get_pdf_font_name()
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("NoteTitle", parent=styles["Title"], fontName=font_name)
        meta_style = ParagraphStyle("NoteMeta", parent=styles["Italic"], fontName=font_name, fontSize=9)
        body_style = ParagraphStyle("NoteBody", parent=styles["Normal"], fontName=font_name, fontSize=10, leading=14, spaceAfter=5)
        h1_style = ParagraphStyle("NoteH1", parent=styles["Heading1"], fontName=font_name)
        h2_style = ParagraphStyle("NoteH2", parent=styles["Heading2"], fontName=font_name, spaceBefore=10, spaceAfter=4)
        h3_style = ParagraphStyle("NoteH3", parent=styles["Heading3"], fontName=font_name, spaceBefore=8, spaceAfter=3)

        def _escape(txt: str) -> str:
            return (
                txt.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )

        story = [
            Paragraph(_escape(title), title_style),
            Paragraph(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}", meta_style),
            Spacer(1, 10),
        ]

        for raw_line in notes_markdown.splitlines():
            line = raw_line.strip()
            if not line:
                story.append(Spacer(1, 4))
                continue
            plain = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            if line.startswith("### "):
                story.append(Paragraph(_escape(plain[4:].strip()), h3_style))
            elif line.startswith("## "):
                story.append(Paragraph(_escape(plain[3:].strip()), h2_style))
            elif line.startswith("# "):
                story.append(Paragraph(_escape(plain[2:].strip()), h1_style))
            elif line.startswith(("- ", "* ")):
                story.append(Paragraph(f"&bull; {_escape(plain[2:].strip())}", body_style))
            else:
                story.append(Paragraph(_escape(plain), body_style))

        if citations:
            story.append(Spacer(1, 12))
            story.append(Paragraph("Source References", h2_style))
            for idx, c in enumerate(citations, start=1):
                ref = f"[{idx}] {c.doc_name} (Page {c.page_number} | {c.heading}): {c.excerpt}"
                story.append(Paragraph(_escape(ref), body_style))

        pdf.build(story)
        return buf.getvalue()

    @staticmethod
    def save_export_file(filename: str, content_bytes: bytes) -> Path:
        """Persist exported notes inside outputs/."""
        safe = sanitize_filename(filename)
        out_path = settings.output_dir / safe
        out_path.write_bytes(content_bytes)
        return out_path
