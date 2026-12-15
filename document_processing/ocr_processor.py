"""OCR processor using Tesseract OCR with automatic RapidOCR fallback."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from config.settings import settings
from document_processing.text_cleaner import clean_extracted_text

try:
    import pytesseract
except Exception:  # pragma: no cover
    pytesseract = None

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:  # pragma: no cover
    RapidOCR = None

_RAPID_OCR_INSTANCE = None


def _get_rapid_ocr():
    global _RAPID_OCR_INSTANCE
    if _RAPID_OCR_INSTANCE is None and RapidOCR is not None:
        _RAPID_OCR_INSTANCE = RapidOCR()
    return _RAPID_OCR_INSTANCE


def is_tesseract_available() -> bool:
    """Return True if pytesseract and a valid Tesseract binary are configured."""
    if pytesseract is None or not settings.tesseract_cmd:
        return False
    return Path(settings.tesseract_cmd).exists()


def ocr_image(image: Image.Image) -> Tuple[str, str]:
    """Run OCR on a PIL Image. Returns (extracted_text, engine_used)."""
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    # 1. Prefer Tesseract OCR if binary is present
    if is_tesseract_available():
        try:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
            text = pytesseract.image_to_string(image, lang="eng")
            cleaned = clean_extracted_text(text)
            if cleaned:
                return cleaned, "tesseract"
        except Exception:
            pass

    # 2. Fallback to RapidOCR (ONNX-based local OCR)
    engine = _get_rapid_ocr()
    if engine is not None:
        try:
            arr = np.array(image)
            result, _ = engine(arr)
            if result:
                lines = [item[1] for item in result if len(item) >= 2 and item[1]]
                cleaned = clean_extracted_text("\n".join(lines))
                return cleaned, "rapidocr"
        except Exception:
            pass

    return "", "none"


def ocr_image_bytes(data: bytes) -> Tuple[str, str]:
    """Run OCR on raw image bytes."""
    with Image.open(io.BytesIO(data)) as img:
        return ocr_image(img)


def read_image_document(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Extract text from a standalone image document via OCR."""
    text, engine = ocr_image_bytes(file_bytes)
    pages: List[Dict[str, Any]] = []
    if text:
        pages.append(
            {
                "page_number": 1,
                "heading": f"OCR Image ({engine})",
                "text": text,
                "ocr_used": True,
            }
        )
    return {
        "file_name": file_name,
        "file_type": Path(file_name).suffix.lower(),
        "num_pages": 1,
        "ocr_used": True,
        "ocr_engine": engine,
        "extraction_status": "Success" if text else f"No text detected (engine={engine})",
        "pages": pages,
    }
