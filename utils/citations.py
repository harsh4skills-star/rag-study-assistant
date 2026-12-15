"""Source citation extraction and formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class Citation:
    """Verified source citation grounded in retrieved chunk metadata."""

    doc_name: str
    doc_id: str
    page_number: int | str
    heading: str
    excerpt: str
    score: float
    chunk_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_name": self.doc_name,
            "doc_id": self.doc_id,
            "page_number": self.page_number,
            "heading": self.heading,
            "excerpt": self.excerpt,
            "score": round(float(self.score), 4),
            "chunk_id": self.chunk_id,
        }


def build_citations(retrieved_items: List[Dict[str, Any]], max_excerpt_len: int = 320) -> List[Citation]:
    """Create deduplicated Citation objects from retrieved chunks without inventing metadata."""
    citations: List[Citation] = []
    seen_keys = set()

    for item in retrieved_items:
        meta = item.get("metadata", {})
        doc_name = str(meta.get("doc_name") or "Unknown Document")
        doc_id = str(meta.get("doc_id") or "")
        page_number = meta.get("page_number")
        if page_number is None or page_number == "":
            page_number = "N/A"
        heading = str(meta.get("heading") or "").strip() or "General Section"
        chunk_id = str(meta.get("chunk_id") or item.get("chunk_id") or "")
        raw_text = str(item.get("text") or "").strip()
        excerpt = raw_text[:max_excerpt_len] + ("..." if len(raw_text) > max_excerpt_len else "")
        score = float(item.get("score", 0.0))

        dedup_key = (doc_name, str(page_number), excerpt[:90])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        citations.append(
            Citation(
                doc_name=doc_name,
                doc_id=doc_id,
                page_number=page_number,
                heading=heading,
                excerpt=excerpt,
                score=score,
                chunk_id=chunk_id,
            )
        )
    return citations


def format_citations_markdown(citations: List[Citation]) -> str:
    """Format citations as clean Markdown blocks."""
    if not citations:
        return "_No supporting passages retrieved from uploaded documents._"

    lines = []
    for idx, c in enumerate(citations, start=1):
        page_label = f"Page {c.page_number}" if str(c.page_number) != "N/A" else "Section"
        lines.append(
            f"**[{idx}] {c.doc_name}** ({page_label} | {c.heading} | Relevance: `{c.score:.2f}`)\n"
            f"> {c.excerpt}"
        )
    return "\n\n".join(lines)
