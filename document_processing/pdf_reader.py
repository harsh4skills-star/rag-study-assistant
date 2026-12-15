"""PDF extraction using PyMuPDF with automatic OCR fallback for scanned pages."""

from __future__ import annotations

import io
from typing import Any, Dict, List

import pymupdf as fitz  # PyMuPDF
from PIL import Image

from config.settings import settings
from document_processing.ocr_processor import ocr_image
from document_processing.text_cleaner import clean_extracted_text


def _infer_page_heading(page: fitz.Page, page_text: str) -> str:
    """Detect the dominant heading quickly from leading lines or top blocks."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    for stripped in lines[:5]:
        # Fast heuristic: short non-sentence-ending title line or numbered heading
        if 4 <= len(stripped) <= 95 and not stripped.endswith((".", ",", ";")):
            return stripped

    try:
        blocks = page.get_text("dict").get("blocks", [])[:6]
        candidates = []
        for block in blocks:
            for line in block.get("lines", [])[:4]:
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in spans).strip()
                max_size = max(float(s.get("size", 0.0)) for s in spans)
                if 4 <= len(line_text) <= 110:
                    candidates.append((max_size, line_text))
        if candidates:
            candidates.sort(key=lambda x: -x[0])
            top_size, top_text = candidates[0]
            if top_size >= 12.0:
                return top_text
    except Exception:
        pass

    return lines[0][:90] if lines else ""


def read_pdf_bytes(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Extract text and page-level metadata from PDF bytes."""
    pages: List[Dict[str, Any]] = []
    any_ocr = False
    ocr_engine = "none"

    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        num_pages = len(doc)
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            page_ocr = False

            # Trigger OCR when page appears scanned/image-only
            if len(cleaned) < settings.ocr_min_text_chars:
                try:
                    pix = page.get_pixmap(dpi=settings.ocr_dpi)
                    with Image.open(io.BytesIO(pix.tobytes("png"))) as img:
                        ocr_text, engine = ocr_image(img)
                    if len(ocr_text) > len(cleaned):
                        cleaned = ocr_text
                        page_ocr = True
                        any_ocr = True
                        ocr_engine = engine
                except Exception:
                    pass

            heading = _infer_page_heading(page, cleaned)
            if cleaned:
                pages.append(
                    {
                        "page_number": idx,
                        "heading": heading or f"Page {idx}",
                        "text": cleaned,
                        "ocr_used": page_ocr,
                    }
                )

    status = "Success" if pages else "No extractable text found"
    return {
        "file_name": file_name,
        "file_type": ".pdf",
        "num_pages": num_pages,
        "ocr_used": any_ocr,
        "ocr_engine": ocr_engine,
        "extraction_status": status,
        "pages": pages,
    }
