"""PPTX extraction using python-pptx preserving slide numbers, titles, tables, and notes."""

from __future__ import annotations

import io
from typing import Any, Dict, List

from pptx import Presentation

from document_processing.text_cleaner import clean_extracted_text


def read_pptx_bytes(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Extract slide text, tables, and speaker notes from PPTX bytes."""
    prs = Presentation(io.BytesIO(file_bytes))
    pages: List[Dict[str, Any]] = []

    for idx, slide in enumerate(prs.slides, start=1):
        title = ""
        if slide.shapes.title and slide.shapes.title.text:
            title = slide.shapes.title.text.strip()

        parts: List[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt and txt != title:
                    parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")

        combined = clean_extracted_text(
            (f"{title}\n" if title else "") + "\n".join(parts)
        )
        if combined:
            pages.append(
                {
                    "page_number": idx,
                    "heading": title or f"Slide {idx}",
                    "text": combined,
                    "ocr_used": False,
                }
            )

    return {
        "file_name": file_name,
        "file_type": ".pptx",
        "num_pages": len(prs.slides),
        "ocr_used": False,
        "ocr_engine": "none",
        "extraction_status": "Success" if pages else "No slide text found",
        "pages": pages,
    }
