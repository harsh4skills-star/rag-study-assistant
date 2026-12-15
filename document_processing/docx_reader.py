"""DOCX extraction using python-docx preserving headings, tables, and page breaks."""

from __future__ import annotations

import io
from typing import Any, Dict, List

from docx import Document
from docx.oxml.ns import qn

from document_processing.text_cleaner import clean_extracted_text


def _paragraph_has_page_break(paragraph) -> bool:
    """Check if paragraph XML contains an explicit or rendered page break."""
    for elem in paragraph._element.iter():
        if elem.tag in (qn("w:lastRenderedPageBreak"),):
            return True
        if elem.tag == qn("w:br") and elem.get(qn("w:type")) == "page":
            return True
    return False


def read_docx_bytes(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Extract paragraphs, headings, and tables from a DOCX file."""
    doc = Document(io.BytesIO(file_bytes))
    pages: List[Dict[str, Any]] = []
    current_page = 1
    current_heading = "Document Overview"
    buffer: List[str] = []

    def _flush_page(page_num: int, heading: str) -> None:
        text = clean_extracted_text("\n".join(buffer))
        if text:
            pages.append(
                {
                    "page_number": page_num,
                    "heading": heading,
                    "text": text,
                    "ocr_used": False,
                }
            )
        buffer.clear()

    for block in doc.element.body:
        tag = block.tag.split("}")[-1]
        if tag == "p":
            # Find matching Paragraph wrapper
            from docx.text.paragraph import Paragraph

            para = Paragraph(block, doc)
            if _paragraph_has_page_break(para) and buffer:
                _flush_page(current_page, current_heading)
                current_page += 1

            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "title" in style_name:
                if buffer and len("\n".join(buffer)) > 900:
                    _flush_page(current_page, current_heading)
                    current_page += 1
                current_heading = text
                buffer.append(f"\n## {text}")
            else:
                buffer.append(text)
        elif tag == "tbl":
            from docx.table import Table

            table = Table(block, doc)
            rows_text = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    rows_text.append(" | ".join(cells))
            if rows_text:
                buffer.append("\n".join(rows_text))

    _flush_page(current_page, current_heading)

    return {
        "file_name": file_name,
        "file_type": ".docx",
        "num_pages": max(len(pages), 1),
        "ocr_used": False,
        "ocr_engine": "none",
        "extraction_status": "Success" if pages else "Empty DOCX document",
        "pages": pages,
    }
