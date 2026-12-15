"""Persistent FAISS vector store with metadata filtering and document deletion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from config.settings import settings
from rag.chunking import DocumentChunk
from rag.embeddings import EmbeddingModel


class FaissVectorStore:
    """Manages a persistent FAISS IndexFlatIP index alongside chunk metadata."""

    def __init__(
        self,
        store_dir: Path | str | None = None,
        embedding_model: EmbeddingModel | None = None,
    ) -> None:
        self.store_dir = Path(store_dir or settings.vector_store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.store_dir / "faiss.index"
        self.meta_path = self.store_dir / "chunks_meta.json"
        self.embedder = embedding_model or EmbeddingModel()
        self.chunks: List[Dict[str, Any]] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists():
            try:
                self.chunks = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.chunks = []
        else:
            self.chunks = []

        if self.index_path.exists() and self.chunks:
            try:
                self.index = faiss.read_index(str(self.index_path))
                if self.index.ntotal == len(self.chunks):
                    return
            except Exception:
                pass

        # Rebuild or initialize empty index
        self._rebuild_index()

    def _save(self) -> None:
        self.meta_path.write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))

    def _rebuild_index(self) -> None:
        dim = self.embedder.dimension
        self.index = faiss.IndexFlatIP(dim)
        if self.chunks:
            texts = [c["text"] for c in self.chunks]
            vectors = self.embedder.embed_documents(texts)
            if len(vectors) > 0:
                self.index.add(vectors)
        self._save()

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        """Embed and append DocumentChunk objects to FAISS and persist."""
        if not chunks:
            return 0
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.embedder.dimension)

        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_documents(texts)
        self.index.add(vectors)
        for c in chunks:
            self.chunks.append(
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "metadata": c.metadata,
                }
            )
        self._save()
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and rebuild the FAISS index."""
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.get("metadata", {}).get("doc_id") != doc_id]
        removed = before - len(self.chunks)
        if removed > 0:
            self._rebuild_index()
        return removed

    def clear_all(self) -> None:
        """Delete all vectors and chunk records."""
        self.chunks = []
        self.index = faiss.IndexFlatIP(self.embedder.dimension)
        self._save()

    def get_chunks(self, doc_ids_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Return stored chunks, optionally filtered by document IDs."""
        if not doc_ids_filter:
            return list(self.chunks)
        allowed = set(doc_ids_filter)
        return [c for c in self.chunks if c.get("metadata", {}).get("doc_id") in allowed]

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_ids_filter: Optional[List[str]] = None,
        page_filter: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Perform cosine-similarity search with optional metadata filtering."""
        if not self.chunks or self.index is None or self.index.ntotal == 0:
            return []

        q_vec = self.embedder.embed_query(query).reshape(1, -1)
        # Over-fetch when filtering by metadata so we still get top_k matches
        fetch_k = len(self.chunks) if (doc_ids_filter or page_filter is not None) else min(top_k * 3, len(self.chunks))
        fetch_k = max(fetch_k, 1)
        scores, indices = self.index.search(q_vec, fetch_k)

        allowed_docs = set(doc_ids_filter) if doc_ids_filter else None
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            item = self.chunks[idx]
            meta = item.get("metadata", {})
            if allowed_docs is not None and meta.get("doc_id") not in allowed_docs:
                continue
            if page_filter is not None and meta.get("page_number") != page_filter:
                continue
            results.append(
                {
                    "chunk_id": item["chunk_id"],
                    "text": item["text"],
                    "metadata": meta,
                    "score": float(max(0.0, score)),
                    "semantic_score": float(max(0.0, score)),
                }
            )
            if len(results) >= top_k:
                break
        return results
