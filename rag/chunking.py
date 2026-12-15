"""Semantic-aware and sentence-preserving document chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from document_processing.text_cleaner import extract_keywords, split_sentences
from utils.validators import sanitize_untrusted_text


@dataclass
class DocumentChunk:
    """Single text chunk with full source metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def chunk_extracted_document(
    extracted: Dict[str, Any],
    doc_id: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[DocumentChunk]:
    """Split extracted document pages into semantically coherent overlapping chunks."""
    c_size = chunk_size or settings.chunk_size
    c_overlap = min(chunk_overlap if chunk_overlap is not None else settings.chunk_overlap, c_size // 2)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=c_size,
        chunk_overlap=c_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "],
        length_function=len,
    )

    chunks: List[DocumentChunk] = []
    global_idx = 0
    file_name = extracted.get("file_name", "Unknown")
    file_type = extracted.get("file_type", "")

    for page in extracted.get("pages", []):
        page_num = page.get("page_number", 1)
        heading = page.get("heading", f"Page {page_num}")
        raw_text = sanitize_untrusted_text(page.get("text", ""))
        if not raw_text.strip():
            continue

        # Build sentence-aware paragraph blocks first so semantic units stay intact
        sentences = split_sentences(raw_text)
        if sentences:
            grouped_blocks: List[str] = []
            current = ""
            for sent in sentences:
                if len(current) + len(sent) + 1 <= c_size:
                    current = f"{current} {sent}".strip()
                else:
                    if current:
                        grouped_blocks.append(current)
                    current = sent
            if current:
                grouped_blocks.append(current)

            # Add sliding sentence/character overlap between blocks
            raw_chunks: List[str] = []
            for i, blk in enumerate(grouped_blocks):
                if len(blk) > c_size * 1.15:
                    raw_chunks.extend(splitter.split_text(blk))
                else:
                    if i > 0 and c_overlap > 0 and raw_chunks:
                        tail = raw_chunks[-1][-c_overlap:]
                        # Align tail to a word boundary
                        space_idx = tail.find(" ")
                        if space_idx != -1:
                            tail = tail[space_idx + 1 :]
                        merged = f"{tail} {blk}".strip() if tail else blk
                        raw_chunks.append(merged if len(merged) <= int(c_size * 1.35) else blk)
                    else:
                        raw_chunks.append(blk)
        else:
            raw_chunks = splitter.split_text(raw_text)

        for piece in raw_chunks:
            piece = piece.strip()
            if len(piece) < 20:
                continue
            chunk_id = f"{doc_id}_p{page_num}_c{global_idx}"
            keywords = extract_keywords(piece, top_n=6)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    metadata={
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "doc_name": file_name,
                        "file_type": file_type,
                        "page_number": page_num,
                        "heading": heading,
                        "chunk_index": global_idx,
                        "ocr_used": bool(page.get("ocr_used", False)),
                        "keywords": keywords,
                    },
                )
            )
            global_idx += 1

    return chunks
