"""Unified document loader supporting PDF, DOCX, PPTX, TXT, CSV, and images."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from document_processing.docx_reader import read_docx_bytes
from document_processing.ocr_processor import read_image_document
from document_processing.pdf_reader import read_pdf_bytes
from document_processing.pptx_reader import read_pptx_bytes
from document_processing.text_cleaner import clean_extracted_text


def read_txt_bytes(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Decode TXT bytes and partition into logical page-sized sections."""
    decoded = ""
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    cleaned = clean_extracted_text(decoded)
    pages: List[Dict[str, Any]] = []
    if cleaned:
        # Split long text files into ~2500-char logical sections for clear citations
        paragraphs = cleaned.split("\n\n")
        buf: List[str] = []
        section_num = 1
        cur_len = 0
        for para in paragraphs:
            buf.append(para)
            cur_len += len(para)
            if cur_len >= 2200:
                pages.append(
                    {
                        "page_number": section_num,
                        "heading": f"Section {section_num}",
                        "text": "\n\n".join(buf),
                        "ocr_used": False,
                    }
                )
                buf.clear()
                cur_len = 0
                section_num += 1
        if buf:
            pages.append(
                {
                    "page_number": section_num,
                    "heading": f"Section {section_num}",
                    "text": "\n\n".join(buf),
                    "ocr_used": False,
                }
            )

    return {
        "file_name": file_name,
        "file_type": ".txt",
        "num_pages": max(len(pages), 1),
        "ocr_used": False,
        "ocr_engine": "none",
        "extraction_status": "Success" if pages else "Empty text file",
        "pages": pages,
    }


def read_csv_bytes(file_bytes: bytes, file_name: str, rows_per_section: int = 30) -> Dict[str, Any]:
    """Parse CSV with pandas and convert row groups into readable structured sections."""
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except pd.errors.EmptyDataError:
        return {
            "file_name": file_name,
            "file_type": ".csv",
            "num_pages": 1,
            "ocr_used": False,
            "ocr_engine": "none",
            "extraction_status": "Empty CSV dataset",
            "pages": [],
        }
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file '{file_name}': {exc}") from exc
    pages: List[Dict[str, Any]] = []
    if not df.empty:
        columns_desc = "Columns: " + ", ".join(str(c) for c in df.columns)
        total_rows = len(df)
        section_num = 1
        for start in range(0, total_rows, rows_per_section):
            chunk_df = df.iloc[start : start + rows_per_section]
            lines = [columns_desc]
            for row_idx, row in chunk_df.iterrows():
                row_items = [f"{col}: {row[col]}" for col in df.columns]
                lines.append(f"Row {int(row_idx) + 1} | " + " ; ".join(row_items))
            pages.append(
                {
                    "page_number": section_num,
                    "heading": f"Rows {start + 1}-{min(start + rows_per_section, total_rows)}",
                    "text": clean_extracted_text("\n".join(lines)),
                    "ocr_used": False,
                }
            )
            section_num += 1

    return {
        "file_name": file_name,
        "file_type": ".csv",
        "num_pages": max(len(pages), 1),
        "ocr_used": False,
        "ocr_engine": "none",
        "extraction_status": "Success" if pages else "Empty CSV dataset",
        "pages": pages,
    }


def load_document(file_bytes: bytes, file_name: str) -> Dict[str, Any]:
    """Dispatch extraction based on file extension with friendly corrupt-file errors."""
    ext = Path(file_name).suffix.lower()
    try:
        if ext == ".pdf":
            return read_pdf_bytes(file_bytes, file_name)
        if ext == ".docx":
            return read_docx_bytes(file_bytes, file_name)
        if ext == ".pptx":
            return read_pptx_bytes(file_bytes, file_name)
        if ext == ".txt":
            return read_txt_bytes(file_bytes, file_name)
        if ext == ".csv":
            return read_csv_bytes(file_bytes, file_name)
        if ext in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
            return read_image_document(file_bytes, file_name)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Unable to read '{file_name}'. The file may be corrupted, encrypted, or invalid ({type(exc).__name__})."
        ) from exc
    raise ValueError(f"Unsupported file extension: {ext}")
